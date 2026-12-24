from typing import Any, Dict

from ddgs import DDGS
from langchain_core.documents import Document

from graph.state import GraphState


def web_search(state: GraphState) -> Dict[str, Any]:
    print("---WEB SEARCH---")

    question = state["question"]
    documents = state.get("documents")

    ddg_results = DDGS().text(
        question,
        max_results=3
    )

    joined_ddg_result = "\n".join(
        result["body"] for result in ddg_results
    )

    web_results = Document(page_content=joined_ddg_result)

    if documents is not None:
        documents.append(web_results)
    else:
        documents = [web_results]

    return {"documents": documents, "question": question}


if __name__ == "__main__":
    result = web_search(
        state={"question": "agent memory", "documents": None}
    )

    print(result)
