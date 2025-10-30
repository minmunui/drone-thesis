# -*- coding: utf-8 -*-
"""
폴더 내 모든 .tif 이미지에 대해 BRISQUE, NIQE 기법을 이용한
이미지 품질 일괄 평가 및 결과 CSV 저장 코드 (pyiqa 대안)

이 스크립트는 지정된 폴더에 있는 모든 .tif 파일을 찾아 이미지 품질을 평가하고,
결과를 터미널에 출력하며, 선택적으로 CSV 파일로 저장합니다.

[주요 기능]
1. 지정된 폴더 내 .tif 파일 자동 탐색
2. 2가지 IQA 모델(BRISQUE, NIQE)을 사용한 일괄 평가
3. 평가 결과를 CSV 파일로 저장하는 기능 (선택 사항)
4. 커맨드 라인 인터페이스를 통한 손쉬운 사용

[실행 방법]
터미널에서 아래와 같이 실행합니다.

# 1. 평가만 진행하고 결과를 터미널에 출력
python eval_alternative.py --input_dir /path/to/your/tif/files

# 2. 평가 후 결과를 지정된 경로에 CSV 파일로 저장
python eval_alternative.py --input_dir /path/to/your/tif/files --output_csv /path/to/save/results.csv

[필요 라이브러리]
pip install image-quality Pillow numpy scipy scikit-image
"""

from PIL import Image
import warnings
import os
import glob
import csv
import argparse
from datetime import datetime
import numpy as np

# image-quality 라이브러리에서 필요한 함수들 import
from imquality import brisque, niqe

# 경고 메시지 무시
warnings.filterwarnings("ignore")
# TIFF 파일 크기 제한 해제
Image.MAX_IMAGE_PIXELS = None

def convert_tif_to_jpg(input_path, output_path, quality=95):
    """
    단일 .tif 파일을 .jpg 파일로 변환합니다.
    
    Args:
        input_path (str): 입력 .tif 파일 경로
        output_path (str): 출력 .jpg 파일 경로
        quality (int): JPEG 품질 (1-100, 기본값: 95)
    
    Returns:
        bool: 변환 성공 여부
    """
    try:
        # .tif 파일 열기
        with Image.open(input_path) as img:
            # RGB 모드로 변환 (JPEG는 RGB만 지원)
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # .jpg로 저장
            img.save(output_path, 'JPEG', quality=quality, optimize=True)
            
        return True
    
    except Exception as e:
        print(f"변환 실패: {input_path} -> {e}")
        return False

def convert_tif_directory_to_jpg(input_dir, output_dir=None, quality=95):
    """
    지정된 디렉토리의 모든 .tif 파일을 .jpg로 변환합니다.
    
    Args:
        input_dir (str): 입력 디렉토리 경로
        output_dir (str): 출력 디렉토리 경로 (None이면 입력 디렉토리와 동일)
        quality (int): JPEG 품질 (1-100, 기본값: 95)
    
    Returns:
        list: 변환된 .jpg 파일 경로 리스트
    """
    if not os.path.isdir(input_dir):
        print(f"오류: 디렉토리를 찾을 수 없습니다 -> {input_dir}")
        return []
    
    # 출력 디렉토리 설정
    if output_dir is None:
        output_dir = input_dir
    elif not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # .tif 파일 목록 검색
    tif_patterns = ['*.tif', '*.TIF', '*.tiff', '*.TIFF']
    tif_files = []
    
    for pattern in tif_patterns:
        search_pattern = os.path.join(input_dir, pattern)
        tif_files.extend(glob.glob(search_pattern))
    
    if not tif_files:
        return []
    
    # 중복 제거
    tif_files = list(set(tif_files))
    converted_files = []
    
    print(f"{len(tif_files)}개의 .tif 파일을 .jpg로 변환합니다...")
    
    for i, tif_file in enumerate(tif_files):
        # 출력 파일명 생성
        filename = os.path.basename(tif_file)
        name_without_ext = os.path.splitext(filename)[0]
        jpg_file = os.path.join(output_dir, f"{name_without_ext}.jpg")
        
        # 이미 변환된 파일이 있으면 스킵
        if os.path.exists(jpg_file):
            converted_files.append(jpg_file)
            continue
        
        print(f"  ({i+1}/{len(tif_files)}) 변환 중: {filename}")
        
        if convert_tif_to_jpg(tif_file, jpg_file, quality):
            converted_files.append(jpg_file)
    
    print(f"변환 완료: {len(converted_files)}개 파일")
    return converted_files

def evaluate_image_quality(image_path):
    """
    이미지 파일에 대해 IQA 점수를 계산합니다.

    Args:
        image_path (str): 평가할 이미지 파일 경로

    Returns:
        dict: 각 평가 기법의 이름과 점수를 담은 딕셔너리.
    """
    results = {}
    
    try:
        # 이미지 로드
        img = Image.open(image_path).convert('RGB')
        img_array = np.array(img)
        
        # BRISQUE 점수 계산 (낮을수록 좋음, 0-100 범위)
        brisque_score = brisque.score(img)
        results['BRISQUE'] = brisque_score
        
        # NIQE 점수 계산 (낮을수록 좋음)
        niqe_score = niqe.score(img)
        results['NIQE'] = niqe_score
        
    except Exception as e:
        print(f"이미지 품질 평가 중 오류: {e}")
        results = {'BRISQUE': None, 'NIQE': None}
    
    return results

def process_directory(input_dir, output_csv_path=None):
    """
    지정된 디렉토리의 모든 .tif 파일에 대해 품질 평가를 수행하고 결과를 저장합니다.

    Args:
        input_dir (str): .tif 파일이 있는 디렉토리 경로.
        output_csv_path (str, optional): 결과를 저장할 CSV 파일 경로.
                                         None이면 저장하지 않습니다.
    """
    if not os.path.isdir(input_dir):
        print(f"오류: 디렉토리를 찾을 수 없습니다 -> {input_dir}")
        return

    # .tif 파일 목록 검색 (대소문자 구분 없이)
    tif_patterns = ['*.tif', '*.TIF', '*.tiff', '*.TIFF']
    tif_files = []
    
    for pattern in tif_patterns:
        search_pattern = os.path.join(input_dir, pattern)
        tif_files.extend(glob.glob(search_pattern))
    
    if not tif_files:
        print(f"경고: '{input_dir}' 디렉토리에서 .tif 파일을 찾을 수 없습니다.")
        return

    # 중복 제거
    tif_files = list(set(tif_files))
    metric_names = ['BRISQUE', 'NIQE']
    
    print("이미지 품질 평가 라이브러리를 초기화했습니다.")
    
    all_results = []
    total_files = len(tif_files)
    print(f"총 {total_files}개의 .tif 파일을 평가합니다.")

    # --- 파일 순회 및 평가 ---
    for i, file_path in enumerate(tif_files):
        try:
            print(f"\n({i+1}/{total_files}) 평가 중: {os.path.basename(file_path)}")
            
            # 품질 평가
            scores = evaluate_image_quality(file_path)
            
            # 결과 출력 및 저장 준비
            current_result = {'filename': os.path.basename(file_path)}
            current_result.update(scores)
            all_results.append(current_result)
            
            # 터미널에 결과 요약 출력
            if all(score is not None for score in scores.values()):
                score_summary = ", ".join([f"{name}: {score:.2f}" for name, score in scores.items()])
                print(f"-> 결과: {score_summary}")
            else:
                print("-> 결과: 평가 실패")

        except Exception as e:
            print(f"파일 처리 중 오류 발생: {file_path}, 오류: {e}")
            continue

    # --- CSV 파일로 저장 ---
    if output_csv_path and all_results:
        try:
            print(f"\n평가 결과를 '{output_csv_path}' 파일로 저장합니다...")
            with open(output_csv_path, 'w', newline='', encoding='utf-8-sig') as csvfile:
                fieldnames = ['filename'] + metric_names
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                
                writer.writeheader()
                writer.writerows(all_results)
            print("저장이 완료되었습니다.")
        except Exception as e:
            print(f"CSV 파일 저장 중 오류 발생: {e}")

    print("\n모든 작업이 완료되었습니다.")

    # 결과 요약 출력
    if all_results:
        print(f"\n=== 평가 결과 요약 ===")
        valid_results = [r for r in all_results if all(r[metric] is not None for metric in metric_names)]
        if valid_results:
            for metric in metric_names:
                scores = [r[metric] for r in valid_results]
                avg_score = sum(scores) / len(scores)
                min_score = min(scores)
                max_score = max(scores)
                print(f"{metric}: 평균 {avg_score:.2f}, 최소 {min_score:.2f}, 최대 {max_score:.2f}")


# --- 메인 실행 부분 ---
"""
실행 방법
python eval_alternative.py --input_dir /path/to/your/tif/files [--output_csv /path/to/save/results.csv]
"""

if __name__ == "__main__":
    # 커맨드 라인 인자 파서 설정
    parser = argparse.ArgumentParser(
        description="폴더 내의 모든 .tif 이미지 파일에 대해 품질을 평가하고 결과를 CSV로 저장합니다.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        '--input_dir', 
        type=str, 
        required=True, 
        help="평가할 .tif 이미지 파일이 들어있는 폴더 경로"
    )
    parser.add_argument(
        '--output_csv', 
        type=str, 
        help="평가 결과를 저장할 CSV 파일의 경로. (선택 사항)\n지정하지 않으면 파일로 저장되지 않습니다."
    )

    args = parser.parse_args()

    # 메인 함수 실행
    process_directory(args.input_dir, args.output_csv)
