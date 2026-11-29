package reporting

import "example.com/fixture/core"

func Audit(a core.Account) string {
	return core.Helper(a) + ":" + a.ID + ":" + a.Format()
}
