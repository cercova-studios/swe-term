package billing

import "example.com/fixture/core"

func RenderBoth(a core.Account, inv core.Invoice) string {
	return a.Format() + ":" + inv.Format() + ":" + a.ID + ":" + inv.ID
}

func Summarize(a core.Account) string {
	return core.Helper(a) + ":" + a.ID
}

func FormatAny(f core.Formatter) string {
	return f.Format()
}
