from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage


llm_writer = ChatOllama(model="qwen3.5:4b", temperature=0, reasoning=False)
llm_reviewer = ChatOllama(model="llama3.1:8b", temperature=0)


def supervisor_node(state):
    last_message = state["messages"][-1]

    if not last_message.name:
        return {"next_step": "Writer"}

    if last_message.name == "Writer":
        return {"next_step": "Reviewer"}

    if last_message.name == "Reviewer":
        if state.get("review_status") == "approved":
            return {"next_step": "FINISH"}
        return {"next_step": "Writer"}

    return {"next_step": "FINISH"}


def writer_node(state):
    task = state["messages"][0].content
    feedback = state.get("feedback", "")

    if feedback:
        prompt = f"""Original request: {task}

Previous draft:
{state['current_story']}

Reviewer feedback: {feedback}

Rewrite the complete story, fixing the issues and following the original request."""
    else:
        prompt = f"Write a story following this request: {task}"

    response = llm_writer.invoke([
        SystemMessage(content="You are a creative story writer. Return only the complete story, following the user's requirements."),
        HumanMessage(content=prompt),
    ])
    story = response.content.strip()

    return {
        "messages": [AIMessage(content=story, name="Writer")],
        "current_story": story,
    }


def reviewer_node(state):
    task = state["messages"][0].content
    story = state["current_story"]

    prompt = f"""Original request:
{task}

Story:
{story}

Check whether the story satisfies every requirement in the original request,
is coherent, and is complete.

If it meets all requirements, reply only APPROVED.
Otherwise, reply REJECTED: followed by specific feedback on what to fix."""

    if not story:
        review = "REJECTED: The story is empty. Write a complete story."
    else:
        response = llm_reviewer.invoke([
            SystemMessage(content="You are a story reviewer. Evaluate the supplied story against the original request."),
            HumanMessage(content=prompt),
        ])
        review = response.content.strip()

    if review and review.splitlines()[0].strip("* .").upper() == "APPROVED":
        status = "approved"
        feedback = ""
    else:
        status = "rejected"
        feedback = review or "The review was empty. Revise the story to satisfy all requirements."

    return {
        "messages": [AIMessage(content=review, name="Reviewer")],
        "review_status": status,
        "feedback": feedback,
    }
