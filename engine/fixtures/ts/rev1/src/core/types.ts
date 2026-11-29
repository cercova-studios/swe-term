export interface Formatter {
  format(): string;
}

export class Account implements Formatter {
  id: string;
  constructor(id: string) {
    this.id = id;
  }
  format(): string {
    return this.id;
  }
}

export class Invoice implements Formatter {
  id: string;
  constructor(id: string) {
    this.id = id;
  }
  format(): string {
    return this.id;
  }
}

export function helper(a: Account): string {
  return a.format();
}

export type Active = Account;
