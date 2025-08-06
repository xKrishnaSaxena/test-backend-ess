from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

router = APIRouter()

@router.get("/graph", response_class=HTMLResponse)
def diagram(request: Request):
    from main import graph
    return f"""
    <html><head>
      <script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
    </head><body>
      <div class="mermaid">{graph.get_graph().draw_mermaid()}</div>
      <script>mermaid.initialize({{startOnLoad:true}});</script>
    </body></html>
    """

@router.get("/graph-req", response_class=HTMLResponse)
def diagram_req(request: Request):
    from main import graph_req
    return f"""
    <html><head>
      <script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
    </head><body>
      <h2>Chat-Req State Graph</h2>
      <div class="mermaid">{graph_req.get_graph().draw_mermaid()}</div>
      <script>mermaid.initialize({{startOnLoad:true}});</script>
    </body></html>
    """

@router.get("/graph-approv", response_class=HTMLResponse)
def diagram_approv(request: Request):
    from main import graph_approv
    return f"""
    <html><head>
      <script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
    </head><body>
      <h2>Chat-Approv State Graph</h2>
      <div class="mermaid">{graph_approv.get_graph().draw_mermaid()}</div>
      <script>mermaid.initialize({{startOnLoad:true}});</script>
    </body></html>
    """
