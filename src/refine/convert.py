# -*- coding: utf-8 -*-
"""
.tif 파일을 .jpg 파일로 변환하는 유틸리티

이 스크립트는 .tif 파일을 일반적인 이미지 뷰어에서 볼 수 있는 .jpg 형식으로 변환합니다.
단일 파일 변환과 폴더 내 모든 .tif 파일 일괄 변환을 지원합니다.

[주요 기능]
1. 단일 .tif 파일을 .jpg로 변환
2. 지정된 폴더 내 모든 .tif 파일 일괄 변환
3. 품질 설정 가능 (기본값: 95)
4. 변환 진행상황 표시
5. 오류 처리 및 로깅

[실행 방법]
# 1. 단일 파일 변환
python tif_to_jpg_converter.py --input file.tif --output file.jpg

# 2. 폴더 내 모든 .tif 파일 변환
python tif_to_jpg_converter.py --input_dir /path/to/tif/folder --output_dir /path/to/jpg/folder

# 3. 품질 설정 (1-100, 기본값: 95)
python tif_to_jpg_converter.py --input_dir /path/to/tif/folder --output_dir /path/to/jpg/folder --quality 90

[필요 라이브러리]
pip install Pillow
"""

import os
import glob
import argparse
from PIL import Image
import warnings
from datetime import datetime

# TIFF 파일 크기 제한 해제
Image.MAX_IMAGE_PIXELS = None
# 경고 메시지 무시
warnings.filterwarnings("ignore")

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

def convert_directory(input_dir, output_dir, quality=95):
    """
    지정된 디렉토리의 모든 .tif 파일을 .jpg로 변환합니다.
    
    Args:
        input_dir (str): 입력 디렉토리 경로
        output_dir (str): 출력 디렉토리 경로
        quality (int): JPEG 품질 (1-100, 기본값: 95)
    """
    # 입력 디렉토리 확인
    if not os.path.isdir(input_dir):
        print(f"오류: 입력 디렉토리를 찾을 수 없습니다 -> {input_dir}")
        return
    
    # 출력 디렉토리 생성
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"출력 디렉토리를 생성했습니다: {output_dir}")
    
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
    total_files = len(tif_files)
    
    print(f"총 {total_files}개의 .tif 파일을 변환합니다.")
    print(f"품질 설정: {quality}")
    print(f"출력 디렉토리: {output_dir}")
    print("-" * 50)
    
    success_count = 0
    fail_count = 0
    
    # 파일 변환 시작
    for i, input_file in enumerate(tif_files):
        # 출력 파일명 생성
        filename = os.path.basename(input_file)
        name_without_ext = os.path.splitext(filename)[0]
        output_file = os.path.join(output_dir, f"{name_without_ext}.jpg")
        
        print(f"({i+1}/{total_files}) 변환 중: {filename}")
        
        # 변환 실행
        if convert_tif_to_jpg(input_file, output_file, quality):
            success_count += 1
            print(f"  ✓ 성공: {os.path.basename(output_file)}")
        else:
            fail_count += 1
            print(f"  ✗ 실패: {filename}")
    
    # 결과 요약
    print("-" * 50)
    print(f"변환 완료!")
    print(f"성공: {success_count}개")
    print(f"실패: {fail_count}개")
    print(f"총 처리: {total_files}개")

def convert_single_file(input_file, output_file=None, quality=95):
    """
    단일 .tif 파일을 .jpg로 변환합니다.
    
    Args:
        input_file (str): 입력 .tif 파일 경로
        output_file (str, optional): 출력 .jpg 파일 경로. None이면 자동 생성
        quality (int): JPEG 품질 (1-100, 기본값: 95)
    """
    # 입력 파일 확인
    if not os.path.isfile(input_file):
        print(f"오류: 입력 파일을 찾을 수 없습니다 -> {input_file}")
        return
    
    # 출력 파일명 자동 생성
    if output_file is None:
        name_without_ext = os.path.splitext(input_file)[0]
        output_file = f"{name_without_ext}.jpg"
    
    # 출력 디렉토리 생성
    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"출력 디렉토리를 생성했습니다: {output_dir}")
    
    print(f"변환 중: {os.path.basename(input_file)} -> {os.path.basename(output_file)}")
    print(f"품질 설정: {quality}")
    
    # 변환 실행
    if convert_tif_to_jpg(input_file, output_file, quality):
        print(f"✓ 변환 성공: {output_file}")
    else:
        print(f"✗ 변환 실패: {input_file}")

def main():
    """메인 함수: 커맨드 라인 인자를 처리하고 적절한 함수를 호출합니다."""
    parser = argparse.ArgumentParser(
        description=".tif 파일을 .jpg 파일로 변환합니다.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    
    # 입력 관련 인자
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        '--input',
        type=str,
        help="변환할 단일 .tif 파일 경로"
    )
    group.add_argument(
        '--input_dir',
        type=str,
        help="변환할 .tif 파일들이 있는 디렉토리 경로"
    )
    
    # 출력 관련 인자
    parser.add_argument(
        '--output',
        type=str,
        help="출력 .jpg 파일 경로 (단일 파일 변환 시 사용)"
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        help="출력 디렉토리 경로 (폴더 변환 시 사용, 기본값: 입력 디렉토리)"
    )
    
    # 품질 설정
    parser.add_argument(
        '--quality',
        type=int,
        default=95,
        help="JPEG 품질 설정 (1-100, 기본값: 95)"
    )
    
    args = parser.parse_args()
    
    # 품질 값 검증
    if not 1 <= args.quality <= 100:
        print("오류: 품질 값은 1-100 사이여야 합니다.")
        return
    
    print("=" * 50)
    print("TIF to JPG 변환기")
    print(f"시작 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 50)
    
    # 단일 파일 변환
    if args.input:
        convert_single_file(args.input, args.output, args.quality)
    
    # 디렉토리 변환
    elif args.input_dir:
        # 출력 디렉토리 기본값 설정
        output_dir = args.output_dir if args.output_dir else args.input_dir
        convert_directory(args.input_dir, output_dir, args.quality)
    
    print("=" * 50)
    print(f"종료 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 50)

if __name__ == "__main__":
    main()
