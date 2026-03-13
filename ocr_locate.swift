#!/usr/bin/env swift
// ocr_locate — Fast text locator using macOS Vision Framework
//
// Usage:
//   ocr_locate <image> <search_text>    Find text and return pixel bbox
//   ocr_locate <image> --all            List all recognized text blocks
//   ocr_locate --version                Print version
//
// Output: JSON to stdout with matches, bboxes, confidence, and timing.
// All coordinates are in pixels with origin at top-left.

import Foundation
import Vision
import AppKit

let VERSION = "1.0.0"

// MARK: - Data types

struct Match: Codable {
    let text: String
    let bbox: [Int]        // [x, y, width, height] in pixels, origin top-left
    let confidence: Float
}

struct Result: Codable {
    let version: String
    let image_size: [Int]  // [width, height]
    let search: String?
    let matches: [Match]
    let all_texts: [Match]?
    let elapsed_ms: Int
}

// MARK: - Main

func main() {
    let args = CommandLine.arguments

    if args.count >= 2 && args[1] == "--version" {
        print("ocr_locate \(VERSION)")
        exit(0)
    }

    guard args.count >= 2 else {
        fputs("""
        Usage: ocr_locate <image_path> [search_text | --all]
               ocr_locate --version

        Find text in an image using macOS Vision Framework OCR.
        Returns JSON with pixel-accurate bounding boxes.

        """, stderr)
        exit(1)
    }

    let imagePath = args[1]
    let searchText = args.count >= 3 ? args[2] : "--all"
    let showAll = searchText == "--all"

    // Load image
    guard FileManager.default.fileExists(atPath: imagePath) else {
        fputs("Error: file not found: \(imagePath)\n", stderr)
        exit(1)
    }

    guard let nsImage = NSImage(contentsOfFile: imagePath) else {
        fputs("Error: cannot load image: \(imagePath)\n", stderr)
        exit(1)
    }

    guard let cgImage = nsImage.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
        fputs("Error: cannot convert to CGImage (unsupported format?)\n", stderr)
        exit(1)
    }

    let imgWidth = cgImage.width
    let imgHeight = cgImage.height

    // Run OCR
    let startTime = DispatchTime.now()

    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["en", "zh-Hans", "zh-Hant", "ja", "ko"]
    request.usesLanguageCorrection = false

    let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
    do {
        try handler.perform([request])
    } catch {
        fputs("Error: OCR failed: \(error.localizedDescription)\n", stderr)
        exit(1)
    }

    let endTime = DispatchTime.now()
    let elapsedMs = Int((endTime.uptimeNanoseconds - startTime.uptimeNanoseconds) / 1_000_000)

    guard let observations = request.results else {
        let result = Result(
            version: VERSION,
            image_size: [imgWidth, imgHeight],
            search: showAll ? nil : searchText,
            matches: [],
            all_texts: showAll ? [] : nil,
            elapsed_ms: elapsedMs
        )
        printJSON(result)
        return
    }

    // Convert observations to matches
    var allMatches: [Match] = []
    for obs in observations {
        guard let candidate = obs.topCandidates(1).first else { continue }

        // Vision uses normalized coords (0,0 = bottom-left)
        // Convert to pixel coords (0,0 = top-left)
        let box = obs.boundingBox
        let x = Int(round(box.origin.x * Double(imgWidth)))
        let y = Int(round((1.0 - box.origin.y - box.height) * Double(imgHeight)))
        let w = Int(round(box.width * Double(imgWidth)))
        let h = Int(round(box.height * Double(imgHeight)))

        allMatches.append(Match(
            text: candidate.string,
            bbox: [x, y, w, h],
            confidence: candidate.confidence
        ))
    }

    // Build result
    if showAll {
        let result = Result(
            version: VERSION,
            image_size: [imgWidth, imgHeight],
            search: nil,
            matches: [],
            all_texts: allMatches,
            elapsed_ms: elapsedMs
        )
        printJSON(result)
    } else {
        // Search: exact contains first, then case-insensitive
        var found = allMatches.filter { $0.text.contains(searchText) }
        if found.isEmpty {
            let lower = searchText.lowercased()
            found = allMatches.filter { $0.text.lowercased().contains(lower) }
        }

        let result = Result(
            version: VERSION,
            image_size: [imgWidth, imgHeight],
            search: searchText,
            matches: found,
            all_texts: found.isEmpty ? allMatches : nil,  // show all texts when no match (debug aid)
            elapsed_ms: elapsedMs
        )
        printJSON(result)
    }
}

func printJSON(_ result: Result) {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    if let data = try? encoder.encode(result),
       let str = String(data: data, encoding: .utf8) {
        print(str)
    }
}

main()
