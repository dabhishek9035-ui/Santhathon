import { useEffect, useRef, useState } from "react";
import { atlas } from "../atlas";
import { askGuide } from "../api/client";
import { steps, type Report } from "../reports";
import { Icon } from "./Icon";

type Condition = (typeof atlas)[number];
export function Guide({ page, report, condition }: { page: string; report: Report | null; condition?: Condition }) {
  const [open, setOpen] = useState(false);
  const [draft, setDraft] = useState("");
  const [messages, setMessages] = useState<{ q: string; a: string }[]>([]);
  const [pending, setPending] = useState("");
  const [error, setError] = useState("");
  const active = useRef<AbortController | null>(null);
  const end = useRef<HTMLDivElement>(null);
  const launcher = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    setMessages([]);
    setDraft("");
    setPending("");
    setError("");
    return () => { active.current?.abort(); active.current = null; };
  }, [page, report?.id, condition?.code]);
  useEffect(() => {
    if (open) end.current?.scrollIntoView({ block: "nearest" });
  }, [messages, pending, open]);

  async function send(text: string) {
    const q = text.trim();
    if (!q || active.current) return;
    const controller = new AbortController();
    active.current = controller;
    setPending(q);
    setDraft("");
    setError("");
    try {
      const recent = messages.slice(-4).flatMap(turn => [
        {role: "user", content: turn.q},
        {role: "assistant", content: turn.a.slice(0, 1800)},
      ]);
      const answer = await askGuide({
        page,
        condition: condition?.code ?? null,
        report: report ? {
          selected: report.result.top_prediction.code,
          thresholdsApplied: Boolean(report.result.thresholds_applied),
          scores: Object.fromEntries(report.result.predictions.map(p => [p.code, p.probability])),
          nextSteps: steps(report),
        } : null,
        messages: [...recent, {role: "user", content: q}],
      }, controller.signal);
      if (!controller.signal.aborted) setMessages(m => [...m, {q, a: answer}]);
    } catch (err) {
      if (!controller.signal.aborted) {
        setError(err instanceof Error ? err.message : "The local guide could not reply.");
        setDraft(q);
      }
    } finally {
      if (active.current === controller) { active.current = null; setPending(""); }
    }
  }
  function close() {
    setOpen(false);
    launcher.current?.focus();
  }
  return (
    <div className="guide">
      {open && (
        <section
          aria-label="Scan guide chat"
          className="chat"
          onKeyDown={(e) => {
            if (e.key === "Escape") close();
          }}
        >
          <div className="panelhead">
            <h2>Scan guide</h2>
            <button aria-label="Close chat" className="bare" onClick={close}>
              <Icon name="close" />
            </button>
          </div>
          <div className="conversation" role="log">
            <p>
              {report
                ? "I can explain the report for " + report.filename + "."
                : "Ask about scanning an image, reading scores, or finding a saved report."}
            </p>
            {messages.map((m, i) => (
              <div key={i}>
                <p className="question">{m.q}</p>
                <p>{m.a}</p>
              </div>
            ))}
            {pending && <><p className="question">{pending}</p><p role="status">Waiting for local Qwen…</p></>}{error && <p role="alert">{error}</p>}<div ref={end} />
          </div>
          <div className="prompts">
            {(condition || report ? ["Precautions", "After diagnosis", "Explain scores"] : ["How do I scan?", "Explain scores", "Uncertain result"]).map(
              (q) => (
                <button disabled={!!pending} key={q} onClick={() => send(q)}>
                  {q}
                </button>
              ),
            )}
          </div>
          <form
            onSubmit={(e) => {
              e.preventDefault();
              send(draft);
            }}
          >
            <input
              autoFocus
              aria-label="Message the guide"
              placeholder="Ask local Qwen…" disabled={!!pending}
              maxLength={500}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
            />
            <button
              className="bare"
              aria-label="Send message"
              disabled={!!pending || !draft.trim()}
            >
              <Icon name="arrow" />
            </button>
          </form>
        </section>
      )}
      <button
        ref={launcher}
        aria-expanded={open}
        className="launcher"
        onClick={() => (open ? close() : setOpen(true))}
      >
        <Icon name="chat" /> Scan guide
      </button>
    </div>
  );
}

