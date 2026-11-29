package rebind

import "example.com/fixture/core"

func ReadActive(x core.Active) string {
	return x.Format()
}
