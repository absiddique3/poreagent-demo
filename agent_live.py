"""The live agent loop: an LLM (via OpenRouter) answers a permeability question by choosing which lab tool to run next.

The API key is passed in by the caller (the visitor's own key). It is used only for the requests in this call:
it is never printed, logged or written to disk.
"""
import json

from openai import OpenAI


def schema(name, description, args):
    props = {a: {"type": "array", "items": {"type": "string"}} if t == "array" else {"type": t} for a, t in args.items()}
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": props, "required": list(args)}}}


def run_tool(lab, tools, name, arguments):
    """Run the tool the model asked for. Errors go back to the model as text, so it can correct itself."""
    try:
        if name not in tools:
            raise ValueError(f"unknown tool {name}")
        return getattr(lab, name)(**json.loads(arguments or "{}"))
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def ask(question, lab, prompt, tools, model, api_key, on_step=None, max_rounds=30):
    """Returns dict(answer, steps, cost, rounds). on_step(name, arguments, result) is called after every tool call."""
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key, timeout=120)
    schemas = [schema(n, d, a) for n, (d, a) in tools.items()]
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": question}]
    steps, cost, answer = [], 0.0, "(no final answer within the round limit)"
    for rounds in range(1, max_rounds + 1):
        reply = client.chat.completions.create(model=model, messages=messages, tools=schemas,
                                               extra_body={"usage": {"include": True}})
        if reply.usage:
            cost += float((reply.usage.model_extra or {}).get("cost", 0) or 0)
        msg = reply.choices[0].message
        if not msg.tool_calls:
            answer = msg.content or ""
            break
        messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
            for c in msg.tool_calls]})
        for c in msg.tool_calls:
            result = json.dumps(run_tool(lab, tools, c.function.name, c.function.arguments))
            steps.append(dict(name=c.function.name, arguments=c.function.arguments, result=result))
            if on_step:
                on_step(c.function.name, c.function.arguments, result)
            messages.append({"role": "tool", "tool_call_id": c.id, "content": result})
    return dict(answer=answer, steps=steps, cost=cost, rounds=rounds)
