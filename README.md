# Whiteboard Content Digitization and Activity Monitoring System

A Computer Vision based classroom assistance system that digitizes handwritten whiteboard content and performs classroom activity monitoring using OCR and object tracking techniques.

---

# Project Overview

This project combines two major computer vision modules:

1. **Whiteboard Content Digitization**

   * Extracts handwritten whiteboard text using OCR.
   * Converts classroom notes into digital text format.

2. **Activity Monitoring System**

   * Detects and tracks people inside classroom videos.
   * Identifies teacher and student movement using object tracking.

The system demonstrates the practical use of OpenCV, OCR, and object detection techniques in smart classroom environments.

---

# Features

## Whiteboard Digitization Module

* Whiteboard image preprocessing
* Grayscale conversion
* Noise reduction
* Thresholding and edge detection
* OCR based text extraction
* Digital text file generation

## Activity Monitoring Module

* Person detection using YOLOv8
* Object tracking using ByteTrack
* Teacher and student identification
* Bounding box visualization
* Head count display
* Annotated output video generation

---

# Workflow

## OCR Workflow

```mermaid
flowchart TD
    A[Input Whiteboard Image] --> B[Grayscale Conversion]
    B --> C[Noise Reduction]
    C --> D[Thresholding]
    D --> E[Edge Detection]
    E --> F[Whiteboard Region Extraction]
    F --> G[EasyOCR Text Recognition]
    G --> H[Confidence Filtering]
    H --> I[Digital Text File Generation]
```

---

## Activity Monitoring Workflow

```mermaid
flowchart TD
    A[Input Classroom Video] --> B[Frame Extraction]
    B --> C[YOLOv8 Person Detection]
    C --> D[ByteTrack Object Tracking]
    D --> E[Tracking ID Assignment]
    E --> F[Teacher Detection Heuristic]
    F --> G[Student Identification]
    G --> H[Bounding Box Visualization]
    H --> I[Head Count Display]
    I --> J[Annotated Output Video]
```

---

# Technologies Used

| Technology | Purpose                      |
| ---------- | ---------------------------- |
| Python     | Main programming language    |
| OpenCV     | Image preprocessing          |
| EasyOCR    | Handwritten text recognition |
| YOLOv8     | Person detection             |
| ByteTrack  | Object tracking              |
| NumPy      | Array operations             |

---

# Installation

## Clone Repository

```bash
git clone <your-repository-link>
cd <repository-folder>
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Usage

## Run OCR Module

```bash
python ocr_module.py
```

---

## Run Activity Monitoring Module

```bash
python classroom_tracker.py --source classroom.mp4
```

---

# Project Structure

```bash
├── classroom_tracker.py
├── ocr_module.py
├── extracted_text.txt
├── input/
├── output/
├── screenshots/
├── requirements.txt
└── README.md
```

---

# Output

## OCR Module

* Extracted handwritten text
* Digital text file generation

## Activity Monitoring Module

* Teacher and student tracking
* Bounding box visualization
* Head count display
* Annotated classroom video

---

# Future Enhancements

* Real-time attendance system
* Speech-to-text integration
* Cloud-based classroom storage
* Real-time analytics dashboard
* Improved handwritten OCR accuracy

---

# References

* OpenCV Documentation
* EasyOCR Documentation
* YOLOv8 Documentation
* ByteTrack Documentation

---
