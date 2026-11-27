"""A local OpenAI-compatible fixture exercises the actual Hermes conversation loop."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
from uuid import uuid4


@contextmanager
def fixture(use_tool=False):
    requests = []
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if "model" not in body or "messages" not in body:
                self.send_error(404)
                return
            requests.append(body)
            seen = any(m.get("role")=="tool" for m in body.get("messages",[]))
            calling = use_tool and not seen
            message = {"role":"assistant","content":"Hermes offline demo complete."}
            if calling:
                message.update(content=None,tool_calls=[dict(id="call_demo",type="function",function={
                    "name":"embodied_state","arguments":json.dumps({"arm":"left"})})])
            base = dict(id="fixture",model=body["model"],created=1)
            reason = "tool_calls" if calling else "stop"
            if body.get("stream"):
                delta = dict(message)
                if calling: delta["tool_calls"][0]["index"] = 0
                part = dict(base,object="chat.completion.chunk",choices=[dict(index=0,delta=delta,finish_reason=None)])
                end = dict(base,object="chat.completion.chunk",choices=[dict(index=0,delta={},finish_reason=reason)])
                data = ("data: "+json.dumps(part)+"\n\ndata: "+json.dumps(end)+"\n\ndata: [DONE]\n\n").encode()
                mime = "text/event-stream"
            else:
                data = json.dumps(dict(base,object="chat.completion",choices=[dict(index=0,message=message,finish_reason=reason)],
                                       usage=dict(prompt_tokens=10,completion_tokens=5,total_tokens=15))).encode()
                mime = "application/json"
            self.send_response(200)
            self.send_header("Content-Type",mime)
            self.send_header("Content-Length",str(len(data)))
            self.end_headers()
            self.wfile.write(data)
    server = ThreadingHTTPServer(("127.0.0.1",0),Handler)
    thread = threading.Thread(target=server.serve_forever,daemon=True)
    thread.start()
    try: yield f"http://127.0.0.1:{server.server_port}/v1",requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def run_agent_demo(use_tool=False):
    from run_agent import AIAgent
    from tools.registry import registry
    from .integration import build
    if use_tool:
        catalog = build(os.environ.get("EMBODIED_HOME",".state"))
        for name,(schema,_) in catalog.entries.items():
            registry.register(name=name,toolset="embodied",schema=schema,
                handler=lambda args,_name=name,**kw:json.dumps(catalog.call(_name,args)))
    with fixture(use_tool) as (url,requests):
        agent = AIAgent(model="fixture-chat",provider="custom",api_mode="chat_completions",
            base_url=url,api_key="offline-placeholder",enabled_toolsets=["embodied"] if use_tool else [],
            max_iterations=4,quiet_mode=True,session_id=uuid4().hex)
        result = agent.run_conversation("Read the simulated left arm." if use_tool else "Reply to the offline smoke test.")
        tool_results = [m.get("content") for req in requests for m in req.get("messages",[]) if m.get("role")=="tool"]
        if result.get("final_response") != "Hermes offline demo complete." or (use_tool and not any('"fake"' in str(m) for m in tool_results)):
            raise RuntimeError(f"Hermes demo failed: {result.get('final_response')}, tool results: {tool_results}")
        return dict(response=result["final_response"],requests=len(requests),tool_results=tool_results)


def main():
    import sys
    print(json.dumps(run_agent_demo("fake" in sys.argv[2:]),ensure_ascii=False))
