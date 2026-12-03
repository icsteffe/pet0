# xelatex + biber for docs/report and docs/slides, output in docs/build/.
# Run from the repo root: latexmk -cd docs/report/report.tex ; latexmk -cd docs/slides/slides.tex
$pdf_mode = 5;
$out_dir = '../build';
$bibtex_use = 2;
add_cus_dep('glo', 'gls', 0, 'run_makeglossaries');
add_cus_dep('acn', 'acr', 0, 'run_makeglossaries');
sub run_makeglossaries {
    my ($base_name, $path) = fileparse($_[0]);
    return system("makeglossaries -d \"$path\" \"$base_name\"");
}
push @generated_exts, 'glo', 'gls', 'glg', 'acn', 'acr', 'alg', 'ist';
