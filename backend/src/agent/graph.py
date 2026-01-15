import os
import re
from pathlib import Path

from agent.tools_and_schemas import SearchQueryList, Reflection
from dotenv import load_dotenv
from langchain_core.messages import AIMessage
from langgraph.types import Send
from langgraph.graph import StateGraph
from langgraph.graph import START, END
from langchain_core.runnables import RunnableConfig

from agent.state import (
    OverallState,
    QueryGenerationState,
    ReflectionState,
    LocalSearchState,
)
from agent.configuration import Configuration
from agent.prompts import (
    get_current_date,
    query_writer_instructions,
    local_searcher_instructions,
    reflection_instructions,
    answer_instructions,
)
from langchain_groq import ChatGroq
from agent.utils import get_research_topic

load_dotenv()

if os.getenv("GROQ_API_KEY") is None:
    raise ValueError("GROQ_API_KEY is not set")


# Nodes
def generate_query(state: OverallState, config: RunnableConfig) -> QueryGenerationState:
    """LangGraph node that generates search queries based on the User's question.

    Uses Gemini 2.0 Flash to create an optimized search queries for web research based on
    the User's question.

    Args:
        state: Current graph state containing the User's question
        config: Configuration for the runnable, including LLM provider settings

    Returns:
        Dictionary with state update, including search_query key containing the generated queries
    """
    configurable = Configuration.from_runnable_config(config)

    # check for custom initial search query count
    if state.get("initial_search_query_count") is None:
        state["initial_search_query_count"] = configurable.number_of_initial_queries

    # init Gemini 2.0 Flash
    llm = ChatGroq(
        model=configurable.query_generator_model,
        temperature=1.0,
        max_retries=2,
    )
    structured_llm = llm.with_structured_output(SearchQueryList)

    # Format the prompt
    current_date = get_current_date()
    formatted_prompt = query_writer_instructions.format(
        current_date=current_date,
        research_topic=get_research_topic(state["messages"]),
        number_queries=state["initial_search_query_count"],
    )
    # Generate the search queries
    result = structured_llm.invoke(formatted_prompt)
    return {"search_query": result.query}


def continue_to_local_search(state: OverallState):
    """LangGraph node that sends the search queries to the local search node.

    This is used to spawn n number of local search nodes, one for each search query.
    """
    return [
        Send("local_search", {
            "search_query": search_query,
            "id": int(idx),
            "search_dir": state.get("search_dir", ""),
        })
        for idx, search_query in enumerate(state["search_query"])
    ]


def search_local_files(search_dir: str, query: str, chunk_size: int = 1500) -> list[dict]:
    """Search local .md files for content matching the query.

    Args:
        search_dir: Directory path to search
        query: Search query string
        chunk_size: Size of text chunks to extract around matches

    Returns:
        List of dicts with 'file_path' and 'content' keys
    """
    results = []
    search_path = Path(search_dir)

    if not search_path.exists():
        return results

    # Extract keywords from query (simple tokenization)
    keywords = [w.lower() for w in re.split(r'\W+', query) if len(w) > 2]

    for md_file in search_path.rglob("*.md"):
        try:
            content = md_file.read_text(encoding="utf-8")
            content_lower = content.lower()

            # Check if any keyword matches
            if any(kw in content_lower for kw in keywords):
                # Find the most relevant chunk
                best_start = 0
                max_matches = 0

                # Sliding window to find chunk with most keyword matches
                for i in range(0, len(content), chunk_size // 2):
                    chunk = content_lower[i:i + chunk_size]
                    matches = sum(1 for kw in keywords if kw in chunk)
                    if matches > max_matches:
                        max_matches = matches
                        best_start = i

                chunk_content = content[best_start:best_start + chunk_size]
                relative_path = md_file.relative_to(search_path)

                results.append({
                    "file_path": str(relative_path),
                    "content": chunk_content,
                    "matches": max_matches,
                })
        except Exception:
            continue

    # Sort by number of matches and return top results
    results.sort(key=lambda x: x["matches"], reverse=True)
    return results[:5]  # Return top 5 most relevant files


def local_search(state: LocalSearchState, config: RunnableConfig) -> OverallState:
    """LangGraph node that performs local file search.

    Searches through local .md files in the specified directory and uses
    Groq LLM to extract and summarize relevant information.

    Args:
        state: Current graph state containing the search query and search directory
        config: Configuration for the runnable

    Returns:
        Dictionary with state update, including sources_gathered and research_results
    """
    configurable = Configuration.from_runnable_config(config)
    search_query = state["search_query"]
    search_dir = state["search_dir"]

    # Search local files
    search_results = search_local_files(search_dir, search_query)

    if not search_results:
        return {
            "sources_gathered": [],
            "search_query": [search_query],
            "web_research_result": [f"No relevant content found for: {search_query}"],
        }

    # Format file contents for LLM
    file_contents = "\n\n---\n\n".join([
        f"**File: {r['file_path']}**\n\n{r['content']}"
        for r in search_results
    ])

    formatted_prompt = local_searcher_instructions.format(
        current_date=get_current_date(),
        research_topic=search_query,
        file_contents=file_contents,
    )

    llm = ChatGroq(
        model=configurable.query_generator_model,
        temperature=0,
        max_retries=2,
    )
    response = llm.invoke(formatted_prompt)

    # Gather sources
    sources_gathered = [
        {"file_path": r["file_path"], "short_url": r["file_path"], "value": r["file_path"]}
        for r in search_results
    ]

    return {
        "sources_gathered": sources_gathered,
        "search_query": [search_query],
        "web_research_result": [response.content],
    }


def reflection(state: OverallState, config: RunnableConfig) -> ReflectionState:
    """LangGraph node that identifies knowledge gaps and generates potential follow-up queries.

    Analyzes the current summary to identify areas for further research and generates
    potential follow-up queries. Uses structured output to extract
    the follow-up query in JSON format.

    Args:
        state: Current graph state containing the running summary and research topic
        config: Configuration for the runnable, including LLM provider settings

    Returns:
        Dictionary with state update, including search_query key containing the generated follow-up query
    """
    configurable = Configuration.from_runnable_config(config)
    # Increment the research loop count and get the reasoning model
    state["research_loop_count"] = state.get("research_loop_count", 0) + 1
    reasoning_model = state.get("reasoning_model", configurable.reflection_model)

    # Format the prompt
    current_date = get_current_date()
    formatted_prompt = reflection_instructions.format(
        current_date=current_date,
        research_topic=get_research_topic(state["messages"]),
        summaries="\n\n---\n\n".join(state["web_research_result"]),
    )
    # init Reasoning Model
    llm = ChatGroq(
        model=reasoning_model,
        temperature=1.0,
        max_retries=2,
    )
    result = llm.with_structured_output(Reflection).invoke(formatted_prompt)

    return {
        "is_sufficient": result.is_sufficient,
        "knowledge_gap": result.knowledge_gap,
        "follow_up_queries": result.follow_up_queries,
        "research_loop_count": state["research_loop_count"],
        "number_of_ran_queries": len(state["search_query"]),
    }


def evaluate_research(
    state: ReflectionState,
    config: RunnableConfig,
) -> OverallState:
    """LangGraph routing function that determines the next step in the research flow.

    Controls the research loop by deciding whether to continue gathering information
    or to finalize the summary based on the configured maximum number of research loops.

    Args:
        state: Current graph state containing the research loop count
        config: Configuration for the runnable, including max_research_loops setting

    Returns:
        String literal indicating the next node to visit ("web_research" or "finalize_summary")
    """
    configurable = Configuration.from_runnable_config(config)
    max_research_loops = (
        state.get("max_research_loops")
        if state.get("max_research_loops") is not None
        else configurable.max_research_loops
    )
    if state["is_sufficient"] or state["research_loop_count"] >= max_research_loops:
        return "finalize_answer"
    else:
        return [
            Send(
                "local_search",
                {
                    "search_query": follow_up_query,
                    "id": state["number_of_ran_queries"] + int(idx),
                    "search_dir": state.get("search_dir", ""),
                },
            )
            for idx, follow_up_query in enumerate(state["follow_up_queries"])
        ]


def finalize_answer(state: OverallState, config: RunnableConfig):
    """LangGraph node that finalizes the research summary.

    Prepares the final output by deduplicating and formatting sources, then
    combining them with the running summary to create a well-structured
    research report with proper citations.

    Args:
        state: Current graph state containing the running summary and sources gathered

    Returns:
        Dictionary with state update, including running_summary key containing the formatted final summary with sources
    """
    configurable = Configuration.from_runnable_config(config)
    reasoning_model = state.get("reasoning_model") or configurable.answer_model

    # Format the prompt
    current_date = get_current_date()
    formatted_prompt = answer_instructions.format(
        current_date=current_date,
        research_topic=get_research_topic(state["messages"]),
        summaries="\n---\n\n".join(state["web_research_result"]),
    )

    # init Reasoning Model
    llm = ChatGroq(
        model=reasoning_model,
        temperature=0,
        max_retries=2,
    )
    result = llm.invoke(formatted_prompt)

    # Collect unique sources used
    unique_sources = []
    seen_paths = set()
    for source in state["sources_gathered"]:
        file_path = source.get("file_path", "")
        if file_path and file_path not in seen_paths:
            seen_paths.add(file_path)
            unique_sources.append(source)

    if unique_sources:
        sources_md = "\n\nSources:\n" + "\n".join(
            f"- [{s['file_path']}]({s['file_path']})" for s in unique_sources
        )
        result.content = result.content.rstrip() + sources_md

    return {
        "messages": [AIMessage(content=result.content)],
        "sources_gathered": unique_sources,
    }


# Create our Agent Graph
builder = StateGraph(OverallState, config_schema=Configuration)

# Define the nodes we will cycle between
builder.add_node("generate_query", generate_query)
builder.add_node("local_search", local_search)
builder.add_node("reflection", reflection)
builder.add_node("finalize_answer", finalize_answer)

# Set the entrypoint as `generate_query`
# This means that this node is the first one called
builder.add_edge(START, "generate_query")
# Add conditional edge to continue with search queries in a parallel branch
builder.add_conditional_edges(
    "generate_query", continue_to_local_search, ["local_search"]
)
# Reflect on the local search results
builder.add_edge("local_search", "reflection")
# Evaluate the research
builder.add_conditional_edges(
    "reflection", evaluate_research, ["local_search", "finalize_answer"]
)
# Finalize the answer
builder.add_edge("finalize_answer", END)

graph = builder.compile(name="local-search-agent")
