LATEX ?= tectonic
SOURCES := article.tex misisarticle.cls fonts.tex LICENSE-template.txt BUILD_RU.md \
           fonts/OFL.txt $(wildcard fonts/*.ttf figures/*.jpg figures/*.pdf)

.PHONY: all article dist clean
all: article

article:
	mkdir -p build
	$(LATEX) -o build article.tex
	test -s build/article.pdf

dist:
	mkdir -p dist
	rm -f dist/misis-article.zip
	zip -q -X dist/misis-article.zip $(SOURCES)

clean:
	rm -f build/article.pdf dist/misis-article.zip
