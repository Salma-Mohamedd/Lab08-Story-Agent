from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphRecursionError
from langchain_core.messages import HumanMessage
from state import AgentState
from nodes import supervisor_node, writer_node, reviewer_node


workflow = StateGraph(AgentState)

workflow.add_node("Supervisor", supervisor_node)
workflow.add_node("Writer", writer_node)
workflow.add_node("Reviewer", reviewer_node)

workflow.add_edge(START, "Supervisor")
workflow.add_edge("Writer", "Supervisor")
workflow.add_edge("Reviewer", "Supervisor")

workflow.add_conditional_edges(
    "Supervisor",
    lambda state: state["next_step"],
    {"Writer": "Writer", "Reviewer": "Reviewer", "FINISH": END},
)

graph = workflow.compile(checkpointer=MemorySaver())


if __name__ == "__main__":
    print("--- Story Writing Team ---")
    task = input("Task: ").strip()

    if not task:
        print("Please enter a story request.")
        raise SystemExit(1)

    print(f"Request: {task}")

    config = {
        "configurable": {"thread_id": "story_1"},
        "recursion_limit": 25,
    }
    initial_state = {"messages": [HumanMessage(content=task)]}

    try:
        for event in graph.stream(initial_state, config=config, stream_mode="updates"):
            for node, update in event.items():
                if node == "Supervisor":
                    print(f"\n[Supervisor] -> {update['next_step']}")
                elif node == "Writer":
                    print(f"\n[Writer]\n{update['current_story']}")
                elif node == "Reviewer":
                    print(f"\n[Reviewer] {update['review_status'].upper()}")
                    print(update["messages"][-1].content)

        snapshot = graph.get_state(config)
        final_state = snapshot.values

        if not snapshot.next and final_state.get("review_status") == "approved":
            with open("story.txt", "w", encoding="utf-8") as file:
                file.write(final_state["current_story"] + "\n")

            print(f"\n[Memory] {len(final_state['messages'])} messages saved in thread story_1.")
            print("[System] Approved story saved to story.txt.")
        else:
            print("\n[System] No approved story was saved.")

    except GraphRecursionError:
        print("\n[System] Revision limit reached. No new approved story was saved.")
        raise SystemExit(1)
    except Exception as error:
        print(f"\nError: {error}")
        raise SystemExit(1)
