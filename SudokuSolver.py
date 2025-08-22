import streamlit as st
import numpy as np
import cv2
import pytesseract
import tempfile

from array import *


class SudokuSolver:
    GRID_SIZE = 9

    @staticmethod
    def main():
        st.title("Sudoku Solver with OCR")
        st.write(
            "Upload a Sudoku puzzle image to extract the grid automatically, or fill it manually."
        )
        #print(pytesseract.get_tesseract_version())

        # File upload for Sudoku image
        uploaded_file = st.file_uploader(
            "Upload an image of a Sudoku puzzle:", type=["png", "jpg", "jpeg"]
        )

        # grid = np.zeros((9, 9), dtype=int)
        # board = np.zeros((9, 9), dtype=int)

        grid = [[0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0]]
        
        board = [[0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0]]

        if uploaded_file:
            with tempfile.NamedTemporaryFile(delete=False) as temp_file:
                temp_file.write(uploaded_file.read())
                temp_file_path = temp_file.name

            #Load and preprocess the image
            image = cv2.imread(temp_file_path)
            st.image(image, caption="Uploaded Image", use_container_width=True)

            preprocessed_image = SudokuSolver.preprocess_image(image)
            st.image(
                preprocessed_image, caption="Preprocessed Image", use_container_width=True
            )

            board = SudokuSolver.extract_sudoku_grid_cells(preprocessed_image)
            SudokuSolver.display_grid_with_colors(board, title="Extracted Sudoku Grid")
        else:
            st.info("Please upload an image to continue.")

        st.write("### You can also fill the grid manually:")
        for i in range(9):
            cols = st.columns(9)
            for j, col in enumerate(cols):
                grid[i][j] = col.number_input(
                    f"Cell ({i+1},{j+1})",
                    min_value=0,
                    max_value=9,
                    value=int(board[i][j]),
                    key=f"cell_{i}_{j}",
                )

        if st.button("Solve"):
            if SudokuSolver.solveBoard(grid, SudokuSolver.GRID_SIZE):
                SudokuSolver.display_grid_with_colors(grid, title="Solved Sudoku Grid")
            else:
                st.error("No solution exists for the given Sudoku puzzle.")

    @staticmethod
    def printBoard(board, GRID_SIZE):
        for row in range(GRID_SIZE):
            if (row % 3 == 0 and row != 0):
                print("---------------------")
            for column in range(GRID_SIZE):
                if (column % 3 == 0 and column != 0):
                    print("|", end=" ")
                print(board[row][column], end=" ")
            print()

    @staticmethod
    def isNumberInRow(board, number, row, GRID_SIZE):
        for i in range(GRID_SIZE):
            if board[row][i] == number:
                return True
        return False
    
    @staticmethod
    def isNumberInColumn(board, number, column, GRID_SIZE):
        for i in range(GRID_SIZE):
            if board[i][column] == number:
                return True
        return False
        
    @staticmethod
    def isNumberInBox(board, number, row, column):
        localBoxRow = row - row % 3
        localBoxColumn = column - column % 3
        i = localBoxRow
        j = localBoxColumn

        for i in range(localBoxRow, localBoxRow + 3):
            for j in range(localBoxColumn, localBoxColumn + 3):
                if board[i][j] == number:
                    return True
        return False
    
    @staticmethod
    def isValidPlacement(board, number, row, column, GRID_SIZE):
        return (not SudokuSolver.isNumberInRow(board, number, row, GRID_SIZE)) and \
        (not SudokuSolver.isNumberInColumn(board, number, column, GRID_SIZE)) and \
        (not SudokuSolver.isNumberInBox(board, number, row, column))

    @staticmethod
    def solveBoard(board, GRID_SIZE):
        for row in range(GRID_SIZE):
            for column in range(GRID_SIZE):
                if board[row][column] == 0:
                    for numberToTry in range(1, GRID_SIZE + 1):
                        if (SudokuSolver.isValidPlacement(board, numberToTry, row, column, GRID_SIZE)):
                            board[row][column] = numberToTry

                            if(SudokuSolver.solveBoard(board, GRID_SIZE)):
                                return True
                            else:
                                board[row][column] = 0
                    return False
        return True
    
    @staticmethod
    def preprocess_image(image):
        """
        Preprocess the input image for better OCR performance.

        Args:
            image (numpy.ndarray): Input image in BGR format.

        Returns:
            numpy.ndarray: Preprocessed binary image with grid lines removed.

        The preprocessing steps include:
        1. Converting to grayscale
        2. Applying Gaussian blur
        3. Applying adaptive thresholding
        4. Removing horizontal and vertical grid lines
        """
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Apply Gaussian Blur
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)

        # Apply adaptive thresholding
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
        )

        # Remove gridlines
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))

        horizontal_lines = cv2.morphologyEx(
            thresh, cv2.MORPH_OPEN, horizontal_kernel, iterations=2
        )
        vertical_lines = cv2.morphologyEx(
            thresh, cv2.MORPH_OPEN, vertical_kernel, iterations=2
        )

        grid_lines = cv2.add(horizontal_lines, vertical_lines)
        grid_removed = cv2.subtract(thresh, grid_lines)

        return grid_removed
    
    @staticmethod
    def extract_sudoku_grid_cells(processed_image):
        """
        Extract and recognize digits from each cell of the Sudoku grid using OCR.

        Args:
            processed_image (numpy.ndarray): Preprocessed binary image of the Sudoku grid.

        Returns:
            numpy.ndarray: 9x9 array containing the recognized digits (0 for empty cells).

        The function:
        1. Divides the image into 81 cells (9x9 grid)
        2. Processes each cell individually
        3. Uses OCR to recognize digits
        4. Returns the complete Sudoku grid as a numpy array
        """
        grid_size = processed_image.shape[0]
        cell_size = grid_size // 9  # Each cell is approximately 1/9th of the grid
        sudoku_grid = np.zeros((9, 9), dtype=int)

        for row in range(9):
            for col in range(9):
                # Extract each cell
                x_start, y_start = col * cell_size, row * cell_size
                x_end, y_end = x_start + cell_size, y_start + cell_size
                cell = processed_image[y_start:y_end, x_start:x_end]

                # Add padding for OCR
                cell = cv2.copyMakeBorder(cell, 5, 5, 5, 5, cv2.BORDER_CONSTANT, value=0)
                cell = cv2.resize(cell, (50, 50))  # Resize to a standard size

                # Run OCR on the cell
                custom_config = r"--oem 3 --psm 10 -c tessedit_char_whitelist=0123456789"
                text = pytesseract.image_to_string(cell, config=custom_config).strip()

                # Parse OCR result
                if text.isdigit():
                    sudoku_grid[row, col] = int(text)

        return sudoku_grid
    
    @staticmethod
    def display_grid_with_colors(grid, title="Sudoku Grid"):
        """
        Display the Sudoku grid in the Streamlit app with colored cells.

        Args:
            grid (numpy.ndarray): 9x9 Sudoku grid to display.
            title (str, optional): Title to display above the grid. Defaults to "Sudoku Grid".

        The function creates an HTML table with:
        - Light blue background for non-empty cells
        - White background for empty cells
        - Black borders for cell separation
        """
        st.write(f"### {title}")
        grid_html = "<table style='border-collapse: collapse;'>"

        for row in grid:
            grid_html += "<tr>"
            for cell in row:
                # Add background color for non-empty cells
                color = "#ADD8E6" if cell != 0 else "#FFFFFF"
                grid_html += f"<td style='border: 1px solid black; width: 30px; height: 30px; text-align: center; background-color: {color};'>{cell if cell != 0 else ''}</td>"
            grid_html += "</tr>"

        grid_html += "</table>"
        st.markdown(grid_html, unsafe_allow_html=True)

if __name__ == '__main__':
    SudokuSolver.main()