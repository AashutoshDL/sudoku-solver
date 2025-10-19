# app/sudoku_solver.py
import cv2
import numpy as np
import pytesseract

def extract_board(img):
    orig = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 11, 2)
    
    # Find largest contour
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest_cnt = max(contours, key=cv2.contourArea)

    peri = cv2.arcLength(largest_cnt, True)
    approx = cv2.approxPolyDP(largest_cnt, 0.02 * peri, True)

    if len(approx) != 4:
        raise Exception("Sudoku grid not found")

    # Warp perspective
    def order_points(pts):
        pts = pts.reshape(4,2)
        new_pts = np.zeros((4,2), dtype="float32")
        s = pts.sum(axis=1)
        new_pts[0] = pts[np.argmin(s)]
        new_pts[2] = pts[np.argmax(s)]
        diff = np.diff(pts, axis=1)
        new_pts[1] = pts[np.argmin(diff)]
        new_pts[3] = pts[np.argmax(diff)]
        return new_pts

    pts = order_points(approx)
    (tl, tr, br, bl) = pts
    max_side = max(
        int(np.linalg.norm(br - bl)),
        int(np.linalg.norm(tr - tl)),
        int(np.linalg.norm(tr - br)),
        int(np.linalg.norm(tl - bl))
    )
    dst = np.array([[0,0], [max_side-1,0], [max_side-1,max_side-1], [0,max_side-1]], dtype="float32")
    M = cv2.getPerspectiveTransform(pts, dst)
    warped = cv2.warpPerspective(orig, M, (max_side, max_side))

    # OCR each cell
    gray_warped = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    thresh_warped = cv2.adaptiveThreshold(gray_warped, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                          cv2.THRESH_BINARY_INV, 11, 2)
    h, w = thresh_warped.shape
    cell_h, cell_w = h // 9, w // 9

    board = []
    for r in range(9):
        row = []
        for c in range(9):
            cell = thresh_warped[r*cell_h:(r+1)*cell_h, c*cell_w:(c+1)*cell_w]
            margin = 5
            cell = cell[margin:-margin, margin:-margin]
            text = pytesseract.image_to_string(cell, config="--psm 10 digits")
            num = ''.join(filter(str.isdigit, text))
            row.append(int(num) if num else 0)
        board.append(row)
    
    return board

# Solver code (bitmask + MRV)
def solve_board(board):
    row_mask = [0]*9
    col_mask = [0]*9
    box_mask = [0]*9

    def box_index(r,c):
        return (r//3)*3 + (c//3)

    for r in range(9):
        for c in range(9):
            num = board[r][c]
            if num != 0:
                bit = 1 << (num-1)
                row_mask[r] |= bit
                col_mask[c] |= bit
                box_mask[box_index(r,c)] |= bit

    def find_best_cell():
        min_candidates = 10
        best_cell = None
        for r in range(9):
            for c in range(9):
                if board[r][c] == 0:
                    used = row_mask[r] | col_mask[c] | box_mask[box_index(r,c)]
                    candidates = 9 - bin(used).count('1')
                    if candidates < min_candidates:
                        min_candidates = candidates
                        best_cell = (r,c)
                        if min_candidates == 1:
                            return best_cell
        return best_cell

    def solver():
        cell = find_best_cell()
        if not cell:
            return True
        r,c = cell
        used = row_mask[r] | col_mask[c] | box_mask[box_index(r,c)]
        for num in range(1,10):
            bit = 1 << (num-1)
            if not (used & bit):
                board[r][c] = num
                row_mask[r] |= bit
                col_mask[c] |= bit
                box_mask[box_index(r,c)] |= bit
                if solver():
                    return True
                board[r][c] = 0
                row_mask[r] &= ~bit
                col_mask[c] &= ~bit
                box_mask[box_index(r,c)] &= ~bit
        return False

    solver()
    return board

# Main function to call from FastAPI
def solve(img):
    original_board = extract_board(img)
    solved_board = [row.copy() for row in original_board]
    solved_board = solve_board(solved_board)
    return original_board, solved_board
