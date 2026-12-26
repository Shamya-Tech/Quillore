
import json
import re
import ollama
from pyvis.network import Network

MODEL = "llama3.2:1b"


def extract_topology(pdf_text):
    """Generate a hierarchical concept tree from PDF text."""

    pdf_text = pdf_text.strip()

    if not pdf_text:
        raise ValueError("No readable text was found in the PDF.")

    # Sample different sections of longer PDFs
    if len(pdf_text) > 12000:
        part = len(pdf_text) // 4
        pdf_text = (
            pdf_text[:part]
            + "\n\n"
            + pdf_text[part:part * 2]
            + "\n\n"
            + pdf_text[part * 2:part * 3]
            + "\n\n"
            + pdf_text[-part:]
        )

    prompt = f"""
Create an academic concept tree using ONLY the supplied PDF text.

Return a JSON object with this exact structure:
{{
  "nodes": [
    {{
      "id": "1",
      "label": "Main Topic",
      "description": "Short explanation supported by the PDF",
      "evidence": "Short quotation copied from the PDF",
      "parent_id": null
    }},
    {{
      "id": "2",
      "label": "Major Concept",
      "description": "Short explanation supported by the PDF",
      "evidence": "Short quotation copied from the PDF",
      "parent_id": "1"
    }}
  ]
}}

Rules:
- Create 5 to 10 nodes total.
- Exactly one root node must have parent_id set to null.
- Every other node must have a parent_id matching an existing node ID.
- Place major concepts under the root and subtopics under their relevant concepts.
- Use short, specific academic labels.
- Use only concepts supported by the supplied text.
- Do not invent topics or use outside knowledge.
- Evidence must be a short quotation from the supplied text.
- Do not generate edges; parent_id defines the tree.
- IDs must be unique strings.
- Return JSON only.

PDF TEXT:
{pdf_text}
"""

    # Generate the tree, retrying once if the response is unusable
    last_error = None
    data = None

    for attempt in range(2):
        try:
            response = ollama.chat(
                model=MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Return only a valid JSON object. "
                            "Follow the requested schema. "
                            "Do not return prose outside the JSON."
                        )
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                format="json",
                options={
                    "temperature": 0,
                    "num_predict": 1500
                }
            )

            content = response.get("message", {}).get(
                "content", ""
            ).strip()

            if not content:
                raise ValueError("Ollama returned an empty response.")

            # Remove Markdown code fences if present
            content = re.sub(
                r"```(?:json)?",
                "",
                content,
                flags=re.IGNORECASE
            ).replace("```", "").strip()

            start = content.find("{")
            end = content.rfind("}")

            if start == -1 or end < start:
                raise ValueError(
                    "No JSON object was found in the response: "
                    + content[:300]
                )

            data = json.loads(content[start:end + 1])

            # Normalize common alternative response structures
            if not isinstance(data, dict):
                raise ValueError("The JSON response must be an object.")

            nodes = data.get("nodes")

            if not isinstance(nodes, list):
                if isinstance(data.get("concepts"), list):
                    nodes = data["concepts"]
                elif isinstance(data.get("topics"), list):
                    nodes = data["topics"]
                else:
                    raise ValueError(
                        "The JSON response has no node list. "
                        f"Available keys: {list(data.keys())}. "
                        f"Response: {json.dumps(data)[:400]}"
                    )

            normalized_nodes = []

            for i, node in enumerate(nodes):
                if not isinstance(node, dict):
                    raise ValueError(
                        f"Generated topic {i + 1} has an invalid format."
                    )

                node_id = node.get("id", str(i + 1))
                label = node.get(
                    "label",
                    node.get("name", node.get("topic", ""))
                )
                description = node.get(
                    "description",
                    node.get("meaning", "")
                )
                evidence = node.get(
                    "evidence",
                    node.get("quote", "")
                )

                parent_id = node.get(
                    "parent_id",
                    node.get("parent")
                )

                normalized_nodes.append({
                    "id": str(node_id).strip(),
                    "label": str(label).strip(),
                    "description": str(description).strip(),
                    "evidence": str(evidence).strip(),
                    "parent_id": (
                        None if parent_id is None
                        else str(parent_id).strip()
                    )
                })

            data = {"nodes": normalized_nodes}

            # Validate the tree before accepting it
            validate_topology(data)
            break

        except Exception as error:
            last_error = error
            data = None

            if attempt == 0:
                # Give the model a shorter, clearer correction request
                prompt += """

IMPORTANT CORRECTION:
Your previous response was unusable.
Return the exact schema with a top-level "nodes" list.
Each node needs id, label, description, evidence and parent_id.
Create one root and connect every other node to a valid parent.
"""

    if data is None:
        raise ValueError(
            f"Could not generate a valid concept tree: {last_error}"
        ) from last_error

    return data


def validate_topology(data):
    """Check node fields, parents, cycles and root connectivity."""

    nodes = data.get("nodes")

    if not isinstance(nodes, list):
        raise ValueError("The response must contain a node list.")

    if not 5 <= len(nodes) <= 10:
        raise ValueError(
            f"Expected 5–10 nodes but received {len(nodes)}."
        )

    node_by_id = {}

    for node in nodes:
        if not isinstance(node, dict):
            raise ValueError("A node has an invalid format.")

        for field in ("id", "label", "description", "evidence"):
            if not isinstance(node.get(field), str) or not node[field].strip():
                raise ValueError(
                    f"A node has a missing or empty '{field}' field."
                )

        node_id = node["id"]

        if node_id in node_by_id:
            raise ValueError("Duplicate node IDs were generated.")

        node_by_id[node_id] = node

    roots = [
        node for node in nodes
        if node.get("parent_id") is None
    ]

    if len(roots) != 1:
        raise ValueError(
            "The tree must have exactly one root topic."
        )

    root_id = roots[0]["id"]

    for node in nodes:
        if node["id"] == root_id:
            continue

        parent_id = node.get("parent_id")

        if parent_id is None:
            raise ValueError("The tree contains multiple root topics.")

        if parent_id not in node_by_id:
            raise ValueError(
                f"Parent not found for topic '{node['label']}'."
            )

        if parent_id == node["id"]:
            raise ValueError(
                f"Topic '{node['label']}' cannot be its own parent."
            )

    # Ensure every node eventually reaches the root
    for node in nodes:
        visited = set()
        current = node

        while current["id"] != root_id:
            if current["id"] in visited:
                raise ValueError("The tree contains a cycle.")

            visited.add(current["id"])
            parent_id = current.get("parent_id")

            if parent_id not in node_by_id:
                raise ValueError(
                    f"Topic '{node['label']}' is disconnected."
                )

            current = node_by_id[parent_id]


def render_topology(data):
    """Render an interactive top-down concept tree."""

    validate_topology(data)

    net = Network(
        height="620px",
        width="100%",
        directed=True,
        bgcolor="#101827",
        font_color="#F1F5F9",
        cdn_resources="in_line"
    )

    root_id = next(
        node["id"]
        for node in data["nodes"]
        if node.get("parent_id") is None
    )

    root_color = "#0F766E"
    major_color = "#6366F1"
    subtopic_color = "#334155"

    # Add concept nodes
    for node in data["nodes"]:
        node_id = node["id"]
        parent_id = node.get("parent_id")

        if node_id == root_id:
            color = root_color
            size = 34
        elif parent_id == root_id:
            color = major_color
            size = 27
        else:
            color = subtopic_color
            size = 22

        tooltip = (
            f"Description: {node['description']}\n\n"
            f"PDF evidence: {node['evidence']}"
        )

        net.add_node(
            node_id,
            label=node["label"][:70],
            title=tooltip,
            shape="box",
            color={
                "background": color,
                "border": "#CBD5E1",
                "highlight": {
                    "background": "#14B8A6",
                    "border": "#FFFFFF"
                }
            },
            size=size,
            margin=14,
            font={
                "color": "#FFFFFF",
                "size": 16,
                "face": "Arial"
            },
            borderWidth=1
        )

    # Add only parent-to-child connections
    for node in data["nodes"]:
        parent_id = node.get("parent_id")

        if parent_id is not None:
            net.add_edge(
                parent_id,
                node["id"],
                arrows="to",
                color={
                    "color": "#64748B",
                    "highlight": "#5EEAD4"
                },
                width=2
            )

    net.set_options("""
    {
      "layout": {
        "hierarchical": {
          "enabled": true,
          "direction": "UD",
          "sortMethod": "directed",
          "levelSeparation": 115,
          "nodeSpacing": 180,
          "treeSpacing": 220,
          "blockShifting": true,
          "edgeMinimization": true,
          "parentCentralization": true
        }
      },
      "physics": {
        "enabled": false
      },
      "interaction": {
        "hover": true,
        "navigationButtons": true,
        "keyboard": true,
        "dragNodes": false,
        "zoomView": true
      },
      "edges": {
        "smooth": false,
        "arrows": {
          "to": {
            "enabled": true,
            "scaleFactor": 0.7
          }
        }
      },
      "nodes": {
        "shape": "box",
        "margin": 14
      }
    }
    """)

    return net.generate_html()
