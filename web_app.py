import streamlit as st
import os
import fitz
import cv2
import numpy as np
import pandas as pd
from pyzbar.pyzbar import decode
from PIL import Image
from datetime import datetime
import shutil

# ============================ 全局配置 ============================
ANSWER_SHEET_CONFIG = {
    "total_questions": 44,      
    "questions_per_column": 22, 
    "options_per_question": 3,  
    "max_votes_per_ballot_num": 36,   
    "option_thresholds": {
        "left": [0.35, 0.35, 0.35],  
        "right": [0.35, 0.35, 0.35]  
    },
    "template_coords": {
        "start_x_left": 209,    
        "start_x_right": 669,   
        "start_y": 46,          
        "option_width": 40,     
        "option_height": 24,    
        "horizontal_spacing": 45,  
        "vertical_spacing": 37     
    },
    "rotation_check": {
        "region1": {"x": 110, "y": 900, "width": 100, "height": 35},   
        "region2": {"x": 500, "y": 900, "width": 160, "height": 40},   
        "thresholds": {"region1_max": 0.2, "region2_min": 0.4}         
    },
    "fixed_size": (900, 1000),       
    "pdf_to_images_size":(700, 990),  
    "visualization": True
}

# ========================== 工具与核心逻辑 ==========================
def get_timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def create_dirs(timestamp, temp_base_dir):
    os.makedirs(temp_base_dir, exist_ok=True)
    session_dir = os.path.join(temp_base_dir, f"Debug_{timestamp}")
    os.makedirs(session_dir, exist_ok=True)
    dirs = {
        'pdf_images': os.path.join(session_dir, f"pdf_images_{timestamp}"),
        'visualization': os.path.join(session_dir, f"visualization_{timestamp}"),
        'warped': os.path.join(session_dir, f"warped_images_{timestamp}"),
        'contour_vis': os.path.join(session_dir, f"contour_visualization_{timestamp}")
    }
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    return dirs

def pdf_to_images(input_pdf, output_dir, image_format='png'):
    os.makedirs(output_dir, exist_ok=True)
    pdf_document = fitz.open(input_pdf)
    target_width, target_height = ANSWER_SHEET_CONFIG["pdf_to_images_size"]
    
    for page_num in range(len(pdf_document)):
        page = pdf_document.load_page(page_num)
        rect = page.rect
        zoom_x = target_width / rect.width
        zoom_y = target_height / rect.height
        matrix = fitz.Matrix(zoom_x, zoom_y)
        pix = page.get_pixmap(matrix=matrix)
        ext = 'png' if image_format.lower() == 'png' else 'jpg'
        output_path = os.path.join(output_dir, f'page_{page_num+1:03d}.{ext}')
        pix.save(output_path, jpg_quality=95 if ext == 'jpg' else None)
    pdf_document.close()
    return output_dir

def load_names_from_excel(name_file_path):
    df = pd.read_excel(name_file_path, header=None, names=['编号', '姓名'])
    name_dict = df.set_index('编号')['姓名'].to_dict()
    total = ANSWER_SHEET_CONFIG["total_questions"]
    return [name_dict.get(i+1, f"未知{i+1}") for i in range(total)]

def safe_roi_crop(image, x, y, width, height):
    h, w = image.shape[:2]
    x_start = max(0, int(x)-3)
    y_start = max(0, int(y)-3)
    x_end = min(w, int(x + width+3))
    y_end = min(h, int(y + height+3))
    return image[y_start:y_end, x_start:x_end]

def decode_barcode(pil_image):
    decoded_objects = decode(pil_image)
    for obj in decoded_objects:
        if obj.type in ['CODE128', 'CODE39', 'EAN13']: 
            try:
                data = obj.data.decode('utf-8')
                if data and len(data) > 0: return data
            except UnicodeDecodeError:
                continue
    return None

def load_images(folder_path):
    valid_extensions = ('.png', '.jpg', '.jpeg')
    images = []
    if not os.path.exists(folder_path): return images
    for f in sorted(os.listdir(folder_path)):
        if f.lower().endswith(valid_extensions):
            img_path = os.path.join(folder_path, f)
            with open(img_path, 'rb') as file:
                img_array = np.frombuffer(file.read(), dtype=np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            if img is not None: images.append((img, f))
    return images

def preprocess_image(img, return_edges=True):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    if return_edges:
        binary = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 1)
        return cv2.Canny(binary, 1, 100)
    else:
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return binary

def find_corners(edges):
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: raise ValueError("未检测到任何轮廓")
    max_contour = max(contours, key=cv2.contourArea)
    epsilon = 0.02 * cv2.arcLength(max_contour, True)
    approx = cv2.approxPolyDP(max_contour, epsilon, True)
    while len(approx) != 4 and epsilon < 0.1:
        epsilon += 0.01
        approx = cv2.approxPolyDP(max_contour, epsilon, True)
    if len(approx) != 4: raise ValueError("无法检测到有效的4角答题卡轮廓")
    pts = approx.reshape(4, 2)
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1); rect[0] = pts[np.argmin(s)]; rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1); rect[1] = pts[np.argmin(diff)]; rect[3] = pts[np.argmax(diff)]
    return rect

def perspective_transform(img, corners):
    width, height = ANSWER_SHEET_CONFIG["fixed_size"]
    dst = np.array([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]], dtype="float32")
    M = cv2.getPerspectiveTransform(corners, dst)
    return cv2.warpPerspective(img, M, (width, height))

def check_rotation_regions(warped_img):
    region1 = ANSWER_SHEET_CONFIG["rotation_check"]["region1"]
    region2 = ANSWER_SHEET_CONFIG["rotation_check"]["region2"]
    roi1 = safe_roi_crop(warped_img, region1["x"], region1["y"], region1["width"], region1["height"])
    fill1 = cv2.countNonZero(roi1) / roi1.size if roi1.size > 0 else 0.0
    roi2 = safe_roi_crop(warped_img, region2["x"], region2["y"], region2["width"], region2["height"])
    fill2 = cv2.countNonZero(roi2) / roi2.size if roi2.size > 0 else 0.0
    is_normal = (fill1 <= ANSWER_SHEET_CONFIG["rotation_check"]["thresholds"]["region1_max"] 
                and fill2 >= ANSWER_SHEET_CONFIG["rotation_check"]["thresholds"]["region2_min"])
    return fill1, fill2, not is_normal

def convert_answer_code(answer_code):
    mapping = {0: 0, 1: 1, 2: 2, 4: 3, 3: 12, 5: 13, 6: 23, 7: 123}
    return mapping.get(answer_code, 0)

def detect_answers(warped_img):
    config = ANSWER_SHEET_CONFIG["template_coords"]
    thresholds = ANSWER_SHEET_CONFIG["option_thresholds"]
    answers = [-1] * ANSWER_SHEET_CONFIG["total_questions"]
    fill_ratios = [[] for _ in range(ANSWER_SHEET_CONFIG["total_questions"])]
    doubtful_questions = []

    for col_idx, col_key in enumerate(["left", "right"]):
        start_x = config["start_x_left"] if col_key == "left" else config["start_x_right"]
        offset_q = 0 if col_key == "left" else ANSWER_SHEET_CONFIG["questions_per_column"]
        for q in range(ANSWER_SHEET_CONFIG["questions_per_column"]):
            y = config["start_y"] + q * config["vertical_spacing"]
            question_answers = []
            for opt in range(ANSWER_SHEET_CONFIG["options_per_question"]):
                x = start_x + opt * (config["option_width"] + config["horizontal_spacing"])
                roi = safe_roi_crop(warped_img, x, y, config["option_width"], config["option_height"])
                fill_ratio = cv2.countNonZero(roi) / roi.size if roi.size > 0 else 0.0
                actual_q_idx = q + offset_q
                fill_ratios[actual_q_idx].append(fill_ratio)
                question_answers.append(1 if fill_ratio > thresholds[col_key][opt] else 0)
            
            answer_code = sum([question_answers[i] << i for i in range(len(question_answers))])
            answers_numeric = convert_answer_code(answer_code)
            answers[actual_q_idx] = answers_numeric
            if answers_numeric > 9: doubtful_questions.append(actual_q_idx + 1)
                
    return answers, fill_ratios, doubtful_questions

def generate_comprehensive_report(results, names, output_path):
    total_q = ANSWER_SHEET_CONFIG["total_questions"]
    max_votes = ANSWER_SHEET_CONFIG["max_votes_per_ballot_num"]
    raw_data = {"识别编号": [], "文件名": []}
    for i in range(total_q): raw_data[f"题{i+1}"] = []
    vote_counts = {name: 0 for name in names}
    review_list = []

    for res in results:
        barcode = res["barcode"] or "未知"
        filename = res["filename"]
        raw_data["识别编号"].append(barcode)
        raw_data["文件名"].append(filename)
        
        if res.get("error"):
            review_list.append({"文件名": filename, "识别编号": barcode, "异常类型": "处理崩溃", "详情": res["error_reason"]})
            for i in range(total_q): raw_data[f"题{i+1}"].append("ERROR")
            continue
            
        answers = res["answers"]
        for i in range(total_q): raw_data[f"题{i+1}"].append(answers[i])
            
        if barcode == "未知": review_list.append({"文件名": filename, "识别编号": "无", "异常类型": "未识别到条形码", "详情": "请人工核对"})
        if res.get("rotation_suspected"): review_list.append({"文件名": filename, "识别编号": barcode, "异常类型": "选票倒置", "详情": "涂黑块检测未通过"})

        doubtful = res.get("doubtful_questions", [])
        if doubtful:
            review_list.append({"文件名": filename, "识别编号": barcode, "异常类型": "多选冲突", "详情": f"存疑题号: {','.join(map(str, doubtful))}"})
            continue 

        valid_votes = sum(1 for ans in answers if ans == 1)
        if valid_votes > max_votes:
            review_list.append({"文件名": filename, "识别编号": barcode, "异常类型": "赞同票超限", "详情": f"投了 {valid_votes} 票"})
            continue
            
        for i in range(total_q):
            if answers[i] == 1: vote_counts[names[i]] += 1
                
    raw_df = pd.DataFrame(raw_data)
    tally_df = pd.DataFrame(list(vote_counts.items()), columns=["候选人", "最终有效赞同票"]).sort_values(by="最终有效赞同票", ascending=False)
    review_df = pd.DataFrame(review_list) if review_list else pd.DataFrame([{"提示":"本次运行无任何异常选票"}])

    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        raw_df.to_excel(writer, sheet_name="识别明细", index=False, startrow=2, header=False)
        ws_raw = writer.sheets["识别明细"]
        headers = ["识别编号", "文件名"] + [f"题{i+1}" for i in range(total_q)]
        for col_idx, header in enumerate(headers, 1): ws_raw.cell(row=1, column=col_idx, value=header)
        for col_idx in range(total_q): ws_raw.cell(row=2, column=col_idx + 3, value=names[col_idx])
        tally_df.to_excel(writer, sheet_name="最终计票结果", index=False)
        review_df.to_excel(writer, sheet_name="异常复核清单", index=False)
        
    return review_list, tally_df

def process_ballots(pdf_path, excel_path, temp_dir):
    timestamp = get_timestamp()
    dirs = create_dirs(timestamp, temp_dir)
    output_excel = os.path.join(temp_dir, f"最终识别报告_{timestamp}.xlsx")
    results = []
    
    pdf_images_dir = dirs['pdf_images']
    pdf_to_images(pdf_path, pdf_images_dir)
    names = load_names_from_excel(excel_path)
    
    images = load_images(pdf_images_dir)
    total_imgs = len(images)
    
    progress_bar = st.progress(0)
    status_text = st.empty()

    for idx, (img, filename) in enumerate(images):
        status_text.text(f"正在处理: {filename} ({idx+1}/{total_imgs})...")
        try:
            edges = preprocess_image(img, return_edges=True)
            corners = find_corners(edges)
            warped = perspective_transform(img, corners)
            pil_image = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            barcode_data = decode_barcode(pil_image)
            
            binary = preprocess_image(warped, return_edges=False)
            answers, fill_ratios, doubtful_questions = detect_answers(binary)
            r1_fill, r2_fill, rotation_suspected = check_rotation_regions(binary)

            results.append({
                "barcode": barcode_data,
                "filename": filename,
                "answers": answers,
                "doubtful_questions": doubtful_questions,
                "rotation_suspected": rotation_suspected,
                "error": False
            })
        except Exception as e:
            results.append({
                "barcode": None, "filename": filename,
                "answers": [-1]*ANSWER_SHEET_CONFIG["total_questions"],
                "error": True, "error_reason": str(e)
            })
        progress_bar.progress((idx + 1) / total_imgs)
        
    status_text.text("正在生成三表合一报告...")
    review_list, tally_df = generate_comprehensive_report(results, names, output_excel)
    return output_excel, review_list, tally_df

# ========================== Streamlit 网页 UI ==========================
st.set_page_config(page_title="智能选票统计系统", page_icon="🗳️", layout="wide")

st.title("🗳️ 智能选票识别与统计系统")
st.markdown("只需上传**选票 PDF**和**选票序号 Excel**，一键生成可视化统计报告！")
st.divider()

col1, col2 = st.columns([1, 2])

with col1:
    st.header("⚙️ 1. 上传文件")
    uploaded_pdf = st.file_uploader("📁 上传选票合并 PDF 文件", type=['pdf'])
    uploaded_excel = st.file_uploader("📊 上传选票序号 Excel (喵.xls)", type=['xls', 'xlsx'])
    
    start_btn = st.button("🚀 启动自动化统计", use_container_width=True, type="primary")

with col2:
    st.header("🖥️ 2. 运行状态与结果")
    if start_btn:
        if not uploaded_pdf or not uploaded_excel:
            st.error("⚠️ 请先在左侧上传 PDF 和 Excel 文件！")
        else:
            with st.spinner("系统正在疯狂计算中，请不要关闭网页..."):
                # 创建绝对安全的临时文件夹
                temp_dir = "Web_Temp_Workspace"
                if os.path.exists(temp_dir): shutil.rmtree(temp_dir)
                os.makedirs(temp_dir, exist_ok=True)
                
                pdf_path = os.path.join(temp_dir, "uploaded.pdf")
                excel_path = os.path.join(temp_dir, "uploaded.xlsx")
                
                with open(pdf_path, "wb") as f: f.write(uploaded_pdf.getbuffer())
                with open(excel_path, "wb") as f: f.write(uploaded_excel.getbuffer())
                
                try:
                    # 核心处理
                    out_excel_path, review_list, tally_df = process_ballots(pdf_path, excel_path, temp_dir)
                    
                    st.success("✅ 全部选票处理完毕！")
                    
                    # 预警提示区
                    if review_list:
                        st.warning(f"⚠️ 智能预警：共发现 {len(review_list)} 张异常选票（超限/冲突/无法识别），已隔离不计入总成绩。请下载报告后查看【异常复核清单】。")
                    else:
                        st.info("✅ 完美！本次运行未发现任何多选冲突、超标、或识别失败的选票，结果可信。")
                    
                    # 提供下载按钮
                    with open(out_excel_path, "rb") as f:
                        st.download_button(
                            label="📥 点击这里下载【最终三表合一报告.xlsx】",
                            data=f,
                            file_name=f"选票统计最终结果_{get_timestamp()}.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            use_container_width=True
                        )
                    
                    # 网页上直接预览结果
                    st.write("📊 **前五名计票预览：**")
                    st.dataframe(tally_df.head(5), use_container_width=True)
                    
                except Exception as e:
                    st.error(f"❌ 程序运行崩溃：{str(e)}")
