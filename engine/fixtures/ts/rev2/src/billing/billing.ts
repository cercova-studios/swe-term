import { Account, Invoice, Formatter, helper } from "../core/types";

export function renderBoth(a: Account, inv: Invoice): string {
  // shifted down by one line
  return a.format() + ":" + inv.format() + ":" + a.id + ":" + inv.id;
}

export function summarize(a: Account): string {
  return helper(a);
}

export function formatAny(f: Formatter): string {
  return f.format();
}

export function readDynamic(a: Account, key: string): unknown {
  return (a as unknown as Record<string, unknown>)[key];
}
