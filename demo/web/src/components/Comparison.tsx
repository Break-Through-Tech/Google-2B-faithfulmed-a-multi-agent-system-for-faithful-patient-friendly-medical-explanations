import { AlertTriangle, Bot, CheckCircle2, Network } from "lucide-react";
import type { ReactNode } from "react";
import type { Baseline, ResultEvent } from "../lib/types";
import { Markdown } from "./Markdown";
import { fmt } from "./ui";

const GRADE_TARGET = 8;

interface Flag {
  claim_text: string;
  reason: string | null;
}

function Stat({ label, value, good, hint }: { label: string; value: string; good: boolean | null; hint?: string }) {
  const tone = good === null ? "text-slate-200" : good ? "text-emerald-300" : "text-amber-300";
  return (
    <div className="rounded-xl bg-ink-950/50 px-3 py-2.5 ring-1 ring-inset ring-white/[0.06]">
      <div className="text-[10px] font-semibold uppercase tracking-[0.14em] text-slate-500">{label}</div>
      <div className={`mt-0.5 text-2xl font-bold tabular-nums ${tone}`}>{value}</div>
      {hint && <div className="text-[11px] text-slate-500">{hint}</div>}
    </div>
  );
}

function Column({
  icon,
  title,
  subtitle,
  accent,
  text,
  readability,
  factual,
  flags,
}: {
  icon: ReactNode;
  title: string;
  subtitle: string;
  accent: string;
  text: string;
  readability: ResultEvent["readability"];
  factual: ResultEvent["factual"];
  flags: Flag[];
}) {
  const grade = readability?.flesch_kincaid_grade ?? null;
  const fidelity = factual?.factual_fidelity_estimate ?? null;
  return (
    <div className={`glass flex min-w-0 flex-col overflow-hidden ${accent}`}>
      <div className="flex items-center gap-3 border-b border-white/[0.06] px-5 py-4">
        <div className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-ink-800 ring-1 ring-white/10">{icon}</div>
        <div className="min-w-0">
          <div className="font-semibold text-slate-100">{title}</div>
          <div className="truncate text-xs text-slate-400">{subtitle}</div>
        </div>
      </div>
      <div className="grid grid-cols-3 gap-2 px-5 pt-4">
        <Stat
          label="Reading grade"
          value={fmt(grade, 1)}
          good={grade === null ? null : grade <= GRADE_TARGET}
          hint={grade === null ? undefined : grade <= GRADE_TARGET ? "meets grade-8 target" : "above grade-8 target"}
        />
        <Stat
          label="Fact fidelity"
          value={fmt(fidelity, fidelity !== null && fidelity < 100 ? 1 : 0, "%")}
          good={fidelity === null ? null : fidelity >= 100}
          hint={factual ? `${factual.supported_claims}/${factual.claims_assessed} claims supported` : undefined}
        />
        <Stat
          label="Unsupported"
          value={String(flags.length)}
          good={flags.length === 0}
          hint={flags.length === 0 ? "nothing added" : "added beyond the report"}
        />
      </div>
      {flags.length > 0 && (
        <div className="mx-5 mt-3 space-y-1.5 rounded-xl bg-amber-400/[0.07] p-3 ring-1 ring-inset ring-amber-400/25">
          {flags.map((flag, i) => (
            <div key={i} className="flex gap-2 text-xs">
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-300" />
              <div>
                <span className="text-amber-200">“{flag.claim_text}”</span>
                {flag.reason && <span className="text-slate-400"> {flag.reason}</span>}
              </div>
            </div>
          ))}
        </div>
      )}
      <div className="scroll-thin mt-3 max-h-[30rem] overflow-y-auto px-5 pb-5">
        <Markdown text={text} className="text-sm text-slate-200" />
      </div>
    </div>
  );
}

/** Single-prompt baseline and the multi-agent explanation, side by side with their scores. */
export function Comparison({ result, final }: { result: ResultEvent; final: string }) {
  const baseline: Baseline | null | undefined = result.baseline;
  const ours: Flag[] = result.claims
    .filter((c) => c.clinically_meaningful && (c.classification === "unsupported" || c.classification === "contradicted"))
    .map((c) => ({ claim_text: c.claim_text, reason: c.reason }));
  const theirs: Flag[] = (baseline?.flagged_claims ?? [])
    .filter((c) => c.clinically_meaningful)
    .map((c) => ({ claim_text: c.claim_text, reason: c.reason }));

  return (
    <div className={`grid gap-4 ${baseline ? "lg:grid-cols-2" : ""}`}>
      {baseline && (
        <Column
          icon={<Bot className="h-[18px] w-[18px] text-slate-300" />}
          title="Single agent"
          subtitle="One Gemini prompt, no checking"
          accent=""
          text={baseline.explanation}
          readability={baseline.readability}
          factual={baseline.factual}
          flags={theirs}
        />
      )}
      <Column
        icon={<Network className="h-[18px] w-[18px] text-cyan-300" />}
        title="FaithfulMed multi-agent"
        subtitle="Extractor → Simplifier → Verifier ⇄ Refiner → Readability"
        accent="ring-1 ring-cyan-400/30"
        text={final}
        readability={result.readability}
        factual={result.factual}
        flags={ours}
      />
      {!baseline && (
        <p className="flex items-center gap-2 text-xs text-slate-500">
          <CheckCircle2 className="h-3.5 w-3.5" /> No single-agent baseline was recorded for this report, so only the multi-agent result is shown.
        </p>
      )}
    </div>
  );
}
