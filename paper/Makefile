# One build command: `make` (needs tectonic; fetches TeX packages on first run).
main.pdf: main.tex sections/*.tex refs.bib ../artifacts/t0/macros.tex ../artifacts/t0/table.tex ../artifacts/t0/e2_coverage_v1.tex \
		../artifacts/t0/e2_coverage_tail_v1.tex ../artifacts/probe/macros_t9.tex ../artifacts/probe/macros_probe8b.tex ../artifacts/c2/macros_t10.tex ../documents/viva-slides/macros_setup.tex \
		$(wildcard tables/c1/*.tex tables/c1/macros/*.tex figures/c1/*.pdf)
	tectonic main.tex

# C3 outputs (parth, scripts/c3_paper_outputs.py): prerequisites only once they exist.
main.pdf: $(wildcard ../artifacts/c3/macros_c3.tex ../artifacts/t12/t12_matched_speed.tex ../artifacts/t12/t12_sanity_cost.tex ../artifacts/t12/figures/t12_matched_speed.pdf)

main.pdf: $(wildcard ../artifacts/c3/g3/*.tex)   # the full sweep: scripts/g3_*_outputs.py, g3_budget_table.py

# For double-blind review.  tests/test_paper_anonymous.py checks what must not appear in it.
anonymous: anonymous.pdf
anonymous.pdf: anonymous.tex main.pdf
	tectonic anonymous.tex

.PHONY: clean anonymous
clean:
	rm -f anonymous.pdf main.pdf main.aux main.bbl main.blg main.log main.out
