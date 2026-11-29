import { Active } from "../core/types";

export function readActive(x: Active): string {
  return x.format();
}
