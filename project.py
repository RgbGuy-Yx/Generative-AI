import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph

from states import WorkflowState

load_dotenv()

llm = ChatGroq(
    model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
    temperature=0.4,
)


def editor_node(state: WorkflowState) -> WorkflowState:
    response = llm.invoke(
        "Correct the grammar and improve the tone of the text below. "
        "Preserve its meaning and return only the revised text.\n\n"
        f"{state['raw_text']}"
    )
    return {"edited_text": response.content}


def scriptwriter_node(state: WorkflowState) -> WorkflowState:
    response = llm.invoke(
        "Turn the text below into a concise, engaging script. "
        "Keep its key facts and return only the script.\n\n"
        f"{state['edited_text']}"
    )
    return {"script": response.content}


def hinglish_node(state: WorkflowState) -> WorkflowState:
    response = llm.invoke(
        "Convert the script below into natural Hinglish written in Roman script. "
        "Keep the meaning and return only the Hinglish script.\n\n"
        f"{state['script']}"
    )
    return {"output": response.content}


workflow = StateGraph(WorkflowState)
workflow.add_node("editor", editor_node)
workflow.add_node("scriptwriter", scriptwriter_node)
workflow.add_node("hinglish", hinglish_node)
workflow.add_edge(START, "editor")
workflow.add_edge("editor", "scriptwriter")
workflow.add_edge("scriptwriter", "hinglish")
workflow.add_edge("hinglish", END)

app = workflow.compile()


if __name__ == "__main__":
    raw_text = input("Enter your raw text: ")
    result = app.invoke({"raw_text": raw_text})
    print("\nHinglish output:\n")
    print(result["output"])
