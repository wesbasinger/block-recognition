# Prompt Specification: TUI Math Game MVP

**Role & Goal**
You are an expert Python computer vision developer. We are building an educational Tangible User Interface (TUI) MVP for a math game using Cuisenaire rods. I have a top-down document camera connected to a Linux Mint machine mounted at `/dev/video2`. You will write a Python/OpenCV script to detect these blocks, calculate their values, and trigger a success state. 

**Hardware & Environment**
*   **OS:** Linux Mint
*   **Camera:** USB Document Camera (`/dev/video2`). 
*   **Background:** Solid dark matte surface (no grid).
*   **Objects:** Standard plastic Cuisenaire rods. Their values are dictated by their color/length (e.g., Red = 2, Light Green = 3, Yellow = 5).

**Development Phases (Step-by-Step)**
Please guide me through building this iteratively. Do not write the entire application at once. Start with Phase 1, wait for my confirmation that it works, and then move to Phase 2.

*   **Phase 1: Camera Setup & Calibration**
    *   Write a script to open `/dev/video2` using `cv2.VideoCapture`.
    *   Include a basic GUI slider tool (trackbars) so I can physically place a Red rod (value: 2) and a Light Green rod (value: 3) on the mat and manually tune the HSV lower/upper bounds to isolate their specific colors. 
    *   Print the tuned HSV arrays to the console so we can hardcode them in Phase 2.

*   **Phase 2: Detection & Contours**
    *   Update the script to use the hardcoded HSV values to create masks for Red and Light Green.
    *   Use morphological operations (erode/dilate) to clean up noise.
    *   Use `cv2.findContours` to draw bounding boxes around the detected rods in the live feed.
    *   Label the bounding boxes with their mathematical value (e.g., "2" for Red).

*   **Phase 3: The Math Game Logic**
    *   Implement a simple game loop: The console asks the user to "Make 5".
    *   The script sums the values of the currently detected bounding boxes on the screen.
    *   If the sum equals 5 for three consecutive seconds (to account for the user's hand moving the blocks), print a success message to the terminal.