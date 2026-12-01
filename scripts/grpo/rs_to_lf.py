"""Convert collect_rs.py episodes into a LlamaFactory openai-format SFT jsonl.

Each collect_rs.py line is {"chat": [..openai msgs..], "tools": [..schemas]}.
Output: one LF sample per episode {"messages": chat, "tools": tools}, with
None contents normalized and a length filter (rendered through the model's
own chat template + tools, same as the rollout prompt).

grpo env on 208:
  python rs_to_lf.py \
    "$RS_COLLECT_DIR/retail.jsonl" \
    "$TRAINING_DATA_DIR/rs-reject-sampling-retail.jsonl"

BASE_MODEL defaults to paths.BASE_MODEL (mirrors env.sh).
"""
import json
import os
import sys

from paths import BASE_MODEL as DEFAULT_BASE_MODEL

BASE_MODEL = os.environ.get("BASE_MODEL", DEFAULT_BASE_MODEL)
MAXT = int(os.environ.get("RS_MAX_TOKENS", "12288"))


def norm(chat):
    out = []
    for m in chat:
        role = m.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            continue
        e = {"role": role, "content": m.get("content") or ""}
        tc = m.get("tool_calls")
        if role == "assistant" and tc:
            normed = []
            for c in tc:
                fn = c.get("function") or {"name": c.get("name", ""),
                                           "arguments": c.get("arguments", "{}")}
                args = fn["arguments"]
                if not isinstance(args, str):
                    args = json.dumps(args, ensure_ascii=False)
                normed.append({"type": "function",
                               "function": {"name": fn.get("name", ""),
                                            "arguments": args}})
            e["tool_calls"] = normed
        out.append(e)
    return out


def main():
    src, dst = sys.argv[1], sys.argv[2]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)

    def render_len(chat, tools):
        try:
            return len(tok.apply_chat_template(
                chat, tools=tools or None, add_generation_prompt=False,
                tokenize=True, return_dict=False,
                chat_template_kwargs={"enable_thinking": False}))
        except Exception as exc:
            print("render failed: %r" % (exc,), flush=True)
            return -1

    n_in = n_out = n_short = n_long = n_bad = 0
    lens = []
    with open(src, encoding="utf-8") as fh, open(dst, "w", encoding="utf-8") as out:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            n_in += 1
            ep = json.loads(line)
            chat = norm(ep["chat"])
            tools = ep.get("tools") or None
            if len(chat) < 4 or chat[0].get("role") != "system" \
                    or chat[-1].get("role") != "assistant":
                n_bad += 1
                continue
            L = render_len(chat, tools)
            if L <= 0 or L > MAXT:
                if L > MAXT:
                    n_long += 1
                else:
                    n_bad += 1
                continue
            n_out += 1
            lens.append(L)
            out.write(json.dumps({"messages": chat, "tools": tools},
                                 ensure_ascii=False) + "\n")
    lens.sort()
    q = lambda p: lens[int(p * (len(lens) - 1))] if lens else 0
    print("in=%d out=%d dropped(bad=%d over_len=%d) p50=%d p90=%d p99=%d max=%d maxt=%d"
          % (n_in, n_out, n_bad, n_long, q(0.5), q(0.9), q(0.99), max(lens or [0]), MAXT))
    print("wrote %s" % dst)


if __name__ == "__main__":
    main()
