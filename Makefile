.PHONY: build clean

SWIFT_SRC = ocr_locate.swift
SWIFT_BIN = ocr_locate

build: $(SWIFT_BIN)

$(SWIFT_BIN): $(SWIFT_SRC)
	@echo "Building OCR locator..."
	swiftc -O -o $(SWIFT_BIN) $(SWIFT_SRC)
	@echo "Done: ./$(SWIFT_BIN)"

clean:
	rm -f $(SWIFT_BIN)
