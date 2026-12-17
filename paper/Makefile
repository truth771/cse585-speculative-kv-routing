MAX_BODY_PAGES := 8

.PHONY: pdf figures pages check

pdf:
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

figures:
	cd .. && uv run --locked python -m paper.make_figures

pages: pdf
	@page=$$(sed -n 's/^\\newlabel{endofbody}{{[^}]*}{\([0-9]*\)}.*/\1/p' main.aux); \
	test -n "$$page" || { echo "endofbody label not found"; exit 1; }; \
	echo "Main body ends on page $$page of $(MAX_BODY_PAGES)."; \
	test "$$page" -le $(MAX_BODY_PAGES)

check: pages
	@! grep -nE '\\(todo|budget|figbox|src)\{|\\begin\{outline\}' sections/*.tex
	@! grep -nw 'TK' sections/*.tex
	@! grep -nE '(Citation|Reference) .* undefined' main.log
	@echo "Ready to submit."
