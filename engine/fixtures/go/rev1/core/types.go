package core

type Formatter interface {
	Format() string
}

type Account struct {
	ID string
}

func (a Account) Format() string {
	return a.ID
}

type Invoice struct {
	ID string
}

func (i Invoice) Format() string {
	return i.ID
}

func Helper(a Account) string {
	return a.Format()
}

type Active = Account
