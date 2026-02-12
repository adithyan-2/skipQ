import cv2
import numpy as np
import math
import time
from ultralytics import YOLO

# --- CONFIGURATION ---
WINDOW = "Dual-Cam Smart Cart - Final Security Layer"
cv2.namedWindow(WINDOW)

# 1. INITIALIZE DUAL CAMERAS
cap1 = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap2 = cv2.VideoCapture(1, cv2.CAP_DSHOW)

# Safety check
dual_cam_mode = True
if not cap2.isOpened():
    print("⚠️ Camera 2 not found. Running in Single Camera Mode.")
    dual_cam_mode = False

# Mock DB (Shape + Color)
PRODUCT_DB = {
    ord('1'): {"name": "Coke Zero", "class_type": ["bottle", "can", "cup"], "color": ["black","white"]},
    ord('2'): {"name": "Lays Chips", "class_type": ["bag", "handbag", "suitcase", "backpack"], "color": ["yellow","orange"]},
    ord('3'): {"name": "Gala Apple", "class_type": ["apple", "orange", "fruit", "mouse"], "color": "red"},
    ord('4'): {"name": "Logitech Mouse", "class_type": ["mouse"], "color": "black"},
    ord('5'): {"name": "iPhone 15", "class_type": ["cell phone", "remote", "keyboard"], "color": "black"}
}

IGNORED_CLASSES = ["person", "bed", "tv", "laptop", "chair", "couch", "dining table"]

print("⏳ Loading YOLO Brain...")
model = YOLO("yolo11n.pt") 

def nothing(x): pass

# --- SLIDERS ---
cv2.createTrackbar("Sensitivity", WINDOW, 40, 255, nothing)

# UPDATED: Increased Max Range to 10,000 to handle Dual-Cam noise
cv2.createTrackbar("Motion Thresh", WINDOW, 2000, 10000, nothing) 

cv2.createTrackbar("Stabilize (s)", WINDOW, 2, 10, nothing)

# Zone Sliders (Max Width 1280)
cv2.createTrackbar("Red X", WINDOW, 50, 1280, nothing)
cv2.createTrackbar("Red Y", WINDOW, 50, 480, nothing)
cv2.createTrackbar("Red W", WINDOW, 1000, 1280, nothing)
cv2.createTrackbar("Red H", WINDOW, 300, 480, nothing)
cv2.createTrackbar("Green Inset", WINDOW, 60, 150, nothing)

# --- STATE VARIABLES ---
last_approved_bg = None  
last_frame = None        
stability_timer = 0      
scanned_item = None      
system_status = "IDLE"   

# Memory
approved_inventory = [] 

def calculate_distance(p1, p2):
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def get_dominant_color(img_crop):
    if img_crop.size == 0: return "unknown"
    hsv = cv2.cvtColor(img_crop, cv2.COLOR_BGR2HSV)
    
    # Simple Color Ranges
    colors = {
        "red": [((0, 70, 50), (10, 255, 255)), ((170, 70, 50), (180, 255, 255))],
        "yellow": [((20, 100, 100), (30, 255, 255))],
        "green": [((35, 100, 100), (85, 255, 255))],
        "blue": [((100, 100, 0), (140, 255, 255))],
        "black": [((0, 0, 0), (180, 255, 50))], 
        "white": [((0, 0, 200), (180, 30, 255))]
    }
    
    max_pixels = 0
    best_color = "unknown"
    
    for color_name, ranges in colors.items():
        mask_total = None
        for (lower, upper) in ranges:
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
            if mask_total is None: mask_total = mask
            else: mask_total = cv2.bitwise_or(mask_total, mask)
            
        count = cv2.countNonZero(mask_total)
        if count > max_pixels:
            max_pixels = count
            best_color = color_name
            
    return best_color

def update_tracking(frame):
    global approved_inventory
    results = model.predict(frame, verbose=False, conf=0.25)[0]
    
    current_objects = []
    for box in results.boxes:
        cls_name = model.names[int(box.cls)]
        if cls_name in IGNORED_CLASSES: continue
        x, y, w, h = box.xywh[0]
        current_objects.append({'class': cls_name, 'center': (int(x), int(y)), 'box': [int(x), int(y), int(w), int(h)]})

    unmatched_current_indices = set(range(len(current_objects)))
    
    for mem_idx, memory_item in enumerate(approved_inventory):
        best_dist = 9999
        best_match_idx = -1
        
        for curr_idx, curr_item in enumerate(current_objects):
            if curr_idx not in unmatched_current_indices: continue
            
            if curr_item['class'] == memory_item['class']:
                dist = calculate_distance(memory_item['center'], curr_item['center'])
                if dist < 300 and dist < best_dist:
                    best_dist = dist
                    best_match_idx = curr_idx
        
        if best_match_idx != -1:
            approved_inventory[mem_idx]['center'] = current_objects[best_match_idx]['center']
            approved_inventory[mem_idx]['box'] = current_objects[best_match_idx]['box']
            unmatched_current_indices.remove(best_match_idx)
            
    return current_objects, unmatched_current_indices


# --- MAIN LOOP ---
print("✅ DUAL CAMERA SYSTEM READY.")

while True:
    ret1, frame1 = cap1.read()
    if not ret1: break
    
    if dual_cam_mode:
        ret2, frame2 = cap2.read()
        if not ret2: frame = frame1 
        else:
            if frame1.shape != frame2.shape:
                frame2 = cv2.resize(frame2, (frame1.shape[1], frame1.shape[0]))
            frame = np.hstack((frame1, frame2))
    else:
        frame = frame1

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (21, 21), 0)

    if last_approved_bg is None:
        last_approved_bg = blur.copy()
        last_frame = blur.copy()
        continue

    rx = cv2.getTrackbarPos("Red X", WINDOW)
    ry = cv2.getTrackbarPos("Red Y", WINDOW)
    rw = cv2.getTrackbarPos("Red W", WINDOW)
    rh = cv2.getTrackbarPos("Red H", WINDOW)
    gi = cv2.getTrackbarPos("Green Inset", WINDOW)
    
    h_img, w_img = blur.shape
    rw = min(rw, w_img - rx)
    rh = min(rh, h_img - ry)
    gx, gy = rx + gi, ry + gi
    gw, gh = max(10, rw - 2 * gi), max(10, rh - 2 * gi)

    roi_curr = blur[gy:gy+gh, gx:gx+gw]
    roi_ref  = last_approved_bg[gy:gy+gh, gx:gx+gw]
    roi_last = last_frame[gy:gy+gh, gx:gx+gw]
    
    # 1. LIVE TRACKING
    curr_objs, unmatched_indices = update_tracking(frame)

    # 2. LAYER 1 LOGIC
    pres_thresh = cv2.getTrackbarPos("Sensitivity", WINDOW)
    motion_thresh = cv2.getTrackbarPos("Motion Thresh", WINDOW)
    
    diff_p = cv2.absdiff(roi_curr, roi_ref)
    _, thresh_p = cv2.threshold(diff_p, pres_thresh, 255, cv2.THRESH_BINARY)
    presence_score = cv2.countNonZero(thresh_p)
    
    diff_m = cv2.absdiff(roi_curr, roi_last)
    motion_score = np.sum(diff_m) / 255

    box_color = (0, 255, 0)
    
    if presence_score > 500: 
        if motion_score > motion_thresh:
            system_status = f"👋 MOVING (Score: {int(motion_score)})"
            stability_timer = 0
            box_color = (0, 255, 255) 
        else:
            stability_timer += 1
            stab_secs = cv2.getTrackbarPos("Stabilize (s)", WINDOW)
            fps = 30
            progress = min(1.0, stability_timer / (stab_secs * fps))
            system_status = f"⏳ STABILIZING... {int(progress*100)}%"
            box_color = (255, 255, 0) 
            
            if stability_timer > (stab_secs * fps):
                
                new_candidates_count = len(unmatched_indices)
                
                if new_candidates_count == 0:
                     system_status = "STABLE: Inventory Verified"
                     box_color = (0, 255, 0)
                     last_approved_bg = blur.copy()
                     
                elif scanned_item is None:
                     system_status = "🚨 ALARM: Unscanned Item!"
                     box_color = (0, 0, 255)
                     
                elif new_candidates_count > 1:
                     system_status = f"🚨 ALARM: Count Mismatch! (+{new_candidates_count})"
                     box_color = (0, 0, 255)
                     
                else:
                    idx = list(unmatched_indices)[0]
                    candidate = curr_objs[idx]
                    
                    class_match = candidate['class'] in scanned_item['class_type']
                    
                    cx, cy, cw, ch = candidate['box']
                    y1, y2 = max(0, cy-ch//2), min(h_img, cy+ch//2)
                    x1, x2 = max(0, cx-cw//2), min(w_img, cx+cw//2)
                    obj_crop = frame[y1:y2, x1:x2]
                    
                    detected_color = get_dominant_color(obj_crop)
                    color_match = (detected_color == scanned_item['color']) or (detected_color == "unknown")
                    
                    print(f"🔍 Verify: Class '{candidate['class']}' Color '{detected_color}'")

                    if class_match and color_match:
                        system_status = f"✅ ADDED: {scanned_item['name']}"
                        box_color = (0, 255, 0)
                        
                        approved_inventory.append({
                            'class': candidate['class'], 
                            'color': detected_color,
                            'center': candidate['center'],
                            'box': candidate['box']
                        })
                        last_approved_bg = blur.copy()
                        scanned_item = None
                    else:
                        if not class_match: system_status = f"🚨 WRONG ITEM: Saw {candidate['class']}"
                        else: system_status = f"🚨 COLOR MISMATCH: Saw {detected_color}"
                        box_color = (0, 0, 255)
                
                stability_timer = 0 
    else:
        stability_timer = 0
        box_color = (0, 255, 0)
        
        kept_inventory = []
        for mem_item in approved_inventory:
            is_present = False
            for curr in curr_objs:
                if calculate_distance(mem_item['center'], curr['center']) < 150:
                    is_present = True
                    break
            if is_present: kept_inventory.append(mem_item)
            
        if len(kept_inventory) < len(approved_inventory):
            system_status = "🗑️ Item Removed"
            approved_inventory = kept_inventory
            last_approved_bg = blur.copy()
        elif scanned_item:
            system_status = f"WAITING FOR: {scanned_item['name']}..."
        else:
            system_status = f"IDLE - Count: {len(approved_inventory)}"

    last_frame = blur.copy()

    if dual_cam_mode:
        mid_x = frame1.shape[1]
        cv2.line(frame, (mid_x, 0), (mid_x, frame.shape[0]), (255, 255, 255), 2)

    for item in approved_inventory:
        cx, cy = item['center']
        cv2.circle(frame, (cx, cy), 8, (255, 0, 0), -1) 
        cv2.putText(frame, f"{item['class']}", (cx+12, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,0), 2)

    cv2.rectangle(frame, (gx, gy), (gx+gw, gy+gh), box_color, 2)
    cv2.rectangle(frame, (rx, ry), (rx+rw, ry+rh), (0, 0, 255), 2)
    
    bg_color = (0,0,255) if "ALARM" in system_status or "WRONG" in system_status else (0,0,0)
    cv2.rectangle(frame, (0, 0), (1280, 50), bg_color, -1)
    cv2.putText(frame, system_status, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    
    cv2.imshow(WINDOW, frame)

    key = cv2.waitKey(1)
    if key == ord('q'): break
    elif key in PRODUCT_DB:
        scanned_item = PRODUCT_DB[key]
        print(f"🔫 SCANNED: {scanned_item['name']}")
    elif key == ord('r'):
        approved_inventory = [] 
        last_approved_bg = blur.copy()
        scanned_item = None
        print("🔄 RESET")

cap1.release()
if dual_cam_mode: cap2.release()
cv2.destroyAllWindows()