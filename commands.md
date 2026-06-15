

for only ocr:
python pipeline/run.py class1/english --ocr-only                          # uses the PDF's text layer
python pipeline/run.py class1/english --ocr-only --force-ocr --ocr-lang nep   # real Nepali OCR
python pipeline/run.py class1 --ocr-only                                   # every subject in class1


generating slides
python pipeline/run.py class9/maths --slides-source raw


steps:
create class inside classes eg class8
create subject inside class8, eg english
place the english pdf there
run this command: python pipeline/run.py class8/english --slides-source raw