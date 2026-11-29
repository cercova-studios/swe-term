import { Account, helper } from "../core/types";

export function audit(a: Account): string {
  return helper(a) + ":" + a.id + ":" + a.format();
}
