"""
드론 이미지에서 GPS 좌표를 추출하고 시각화하는 유틸리티 모듈
"""

import os
from typing import List, Tuple, Optional, Dict, Any

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS


def _setup_korean_font():
    """
    matplotlib에서 한국어 폰트를 설정합니다.
    """
    # 한국어 폰트 찾기 (시스템에 설치된 폰트 중에서)
    korean_fonts = [
        'NanumGothic',          # 나눔고딕
        'NanumBarunGothic',     # 나눔바른고딕
        'Malgun Gothic',        # 맑은 고딕 (Windows)
        'AppleGothic',          # 애플고딕 (macOS)
        'Noto Sans CJK KR',     # 구글 노토 산스
        'DejaVu Sans'           # 기본 폰트
    ]
    
    available_fonts = [f.name for f in fm.fontManager.ttflist]
    
    for font in korean_fonts:
        if font in available_fonts:
            plt.rcParams['font.family'] = font
            break
    else:
        # 한국어 폰트가 없으면 기본 설정으로 유니코드 마이너스 사용 안함
        plt.rcParams['axes.unicode_minus'] = False
    
    # 한국어 폰트가 없을 때 경고 메시지는 숨김
    plt.rcParams['axes.unicode_minus'] = False


def _convert_dms_to_decimal(dms_coords: Tuple[float, float, float]) -> float:
    """
    DMS(Degrees, Minutes, Seconds) 형식을 십진수 좌표로 변환합니다.
    
    Args:
        dms_coords: (도, 분, 초) 튜플
        
    Returns:
        float: 십진수 좌표
    """
    degrees, minutes, seconds = dms_coords
    return degrees + minutes / 60.0 + seconds / 3600.0


def _extract_gps_info(exif_data: Dict[int, Any]) -> Optional[Dict[int, Any]]:
    """
    EXIF 데이터에서 GPS 정보를 추출합니다.
    
    Args:
        exif_data: 이미지의 EXIF 데이터
        
    Returns:
        GPS 정보 딕셔너리 또는 None
    """
    for tag, value in exif_data.items():
        if TAGS.get(tag) == 'GPSInfo':
            return value
    return None


def plot_coord(coords: List[Tuple[float, float]], output_path: str, reverse_xy:bool = True) -> None:
    """
    좌표 리스트를 2D 평면에 플롯하고 지정된 경로에 저장합니다.

    Args:
        coords: (x, y) 좌표 튜플의 리스트
        output_path: 플롯이 저장될 파일 경로
        
    Raises:
        ValueError: 좌표 리스트가 비어있는 경우
    """
    if not coords:
        raise ValueError("좌표 리스트가 비어있습니다.")
    
    # 한국어 폰트 설정
    _setup_korean_font()
    
    # 좌표를 x, y 리스트로 분리
    x_coords, y_coords = zip(*coords)
    
    if reverse_xy:
        # x, y 좌표를 반전 (경도, 위도 순서로)
        x_coords, y_coords = y_coords, x_coords

    # 플롯 생성
    plt.figure(figsize=(12, 10))
    plt.scatter(x_coords, y_coords, color='blue', marker='o', alpha=0.7, s=30)
    
    # 한국어 제목과 레이블 설정
    plt.title('드론 촬영 GPS 좌표 분포도', fontsize=16, pad=20)
    plt.xlabel('경도 (Longitude)', fontsize=14)
    plt.ylabel('위도 (Latitude)', fontsize=14)
    
    # 격자와 스타일 설정
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tick_params(axis='both', which='major', labelsize=12)
    
    # 축 범위를 데이터에 맞게 조정
    plt.axis('equal')
    plt.tight_layout()
    
    # 좌표 정보 텍스트 추가
    coord_count = len(coords)
    lat_range = max(y_coords) - min(y_coords)
    lon_range = max(x_coords) - min(x_coords)
    
    info_text = (f'총 좌표 개수: {coord_count}\n'
                f'위도 범위: {lat_range:.6f}°\n'
                f'경도 범위: {lon_range:.6f}°')
    
    plt.text(0.02, 0.98, info_text, transform=plt.gca().transAxes, 
             verticalalignment='top', bbox=dict(boxstyle='round', 
             facecolor='wheat', alpha=0.8), fontsize=10)
    
    # 플롯을 지정된 경로에 저장
    plt.savefig(output_path, dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.close()
    
    print(f"플롯이 저장되었습니다: {output_path}")


def read_coord_from_file(file_path: str) -> Tuple[float, float]:
    """
    이미지 파일의 EXIF 데이터에서 GPS 좌표를 읽어와 튜플로 반환합니다.
    
    Args:
        file_path: GPS 정보가 포함된 이미지 파일 경로

    Returns:
        (위도, 경도) 튜플
        
    Raises:
        ValueError: EXIF 데이터나 GPS 정보가 없는 경우
        FileNotFoundError: 파일이 없는 경우
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"파일을 찾을 수 없습니다: {file_path}")
    
    try:
        # 이미지 파일 열기
        with Image.open(file_path) as img:
            # EXIF 데이터 추출
            exif_data = img._getexif()
    except Exception as e:
        raise ValueError(f"이미지 파일을 읽을 수 없습니다: {e}")
    
    if not exif_data:
        raise ValueError(f"EXIF 데이터가 없습니다: {file_path}")
    
    # EXIF 데이터에서 GPS 정보 찾기
    gps_info = _extract_gps_info(exif_data)
    
    if not gps_info:
        raise ValueError(f"GPS 정보가 없습니다: {file_path}")
    
    try:
        # GPS 정보를 좌표로 변환 (GPSLatitude: 2, GPSLongitude: 4)
        lat = _convert_dms_to_decimal(gps_info[2])
        lon = _convert_dms_to_decimal(gps_info[4])
        
        # 남반구/서반구 처리
        if gps_info.get(1) == 'S':  # GPSLatitudeRef
            lat = -lat
        if gps_info.get(3) == 'W':  # GPSLongitudeRef
            lon = -lon
            
        return (lat, lon)
    except (KeyError, IndexError, TypeError) as e:
        raise ValueError(f"GPS 좌표 변환 중 오류 발생: {e}")


def read_coords_from_dir(dir_path: str, file_extensions: Optional[List[str]] = None) -> List[Tuple[float, float]]:
    """
    디렉토리의 모든 이미지 파일에서 좌표를 읽어와 리스트로 반환합니다.

    Args:
        dir_path: 이미지 파일들이 있는 디렉토리 경로
        file_extensions: 처리할 파일 확장자 리스트 (기본값: ['.jpg', '.jpeg', '.tiff', '.tif'])

    Returns:
        (위도, 경도) 튜플의 리스트
        
    Raises:
        ValueError: 디렉토리가 존재하지 않는 경우
    """
    if not os.path.exists(dir_path):
        raise ValueError(f"디렉토리가 존재하지 않습니다: {dir_path}")
    
    if not os.path.isdir(dir_path):
        raise ValueError(f"경로가 디렉토리가 아닙니다: {dir_path}")
    
    if file_extensions is None:
        file_extensions = ['.jpg', '.jpeg', '.tiff', '.tif']
    
    # 확장자를 소문자로 변환
    file_extensions = [ext.lower() for ext in file_extensions]
    
    coords = []
    processed_files = 0
    skipped_files = 0
    
    for filename in sorted(os.listdir(dir_path)):
        file_ext = os.path.splitext(filename)[1].lower()
        
        if file_ext in file_extensions:
            file_path = os.path.join(dir_path, filename)
            try:
                coord = read_coord_from_file(file_path)
                coords.append(coord)
                processed_files += 1
            except (ValueError, FileNotFoundError) as e:
                print(f"파일 처리 중 오류 (건너뜀): {filename} - {e}")
                skipped_files += 1
    
    print(f"처리 완료: {processed_files}개 파일 성공, {skipped_files}개 파일 건너뜀")
    
    return coords


def plot_coord_with_labels(coords: List[Tuple[float, float]], 
                          output_path: str,
                          labels: List[str] = None,
                          title: str = "GPS 좌표 분포도"
                          ) -> None:
    """
    좌표 리스트를 레이블과 함께 플롯하고 지정된 경로에 저장합니다.

    Args:
        coords: (x, y) 좌표 튜플의 리스트
        output_path: 플롯이 저장될 파일 경로
        labels: 각 좌표에 대응하는 레이블 리스트
        title: 플롯 제목
        
    Raises:
        ValueError: 좌표 리스트가 비어있거나 좌표와 레이블 개수가 다른 경우
    """
    if not coords:
        raise ValueError("좌표 리스트가 비어있습니다.")
    
    if labels is None or not isinstance(labels, list):
        labels = [''] * len(coords)  # 레이블이 없으면 빈 문자열로 초기화
    
    if len(coords) != len(labels):
        raise ValueError("좌표와 레이블의 개수가 일치하지 않습니다.")
    
    # 한국어 폰트 설정
    _setup_korean_font()
    
    # 좌표를 x, y 리스트로 분리
    x_coords, y_coords = zip(*coords)

    # 플롯 생성
    plt.figure(figsize=(14, 10))
    scatter = plt.scatter(x_coords, y_coords, color='red', marker='o', 
                         alpha=0.7, s=50, edgecolors='darkred', linewidth=1)
    
    # 각 점에 레이블 추가
    for i, (x, y, label) in enumerate(zip(x_coords, y_coords, labels)):
        plt.annotate(label, (x, y), xytext=(5, 5), textcoords='offset points',
                    fontsize=8, alpha=0.8, bbox=dict(boxstyle='round,pad=0.2', 
                    facecolor='yellow', alpha=0.7))
    
    # 한국어 제목과 레이블 설정
    plt.title(title, fontsize=16, pad=20)
    plt.xlabel('경도 (Longitude)', fontsize=14)
    plt.ylabel('위도 (Latitude)', fontsize=14)
    
    # 격자와 스타일 설정
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tick_params(axis='both', which='major', labelsize=12)
    
    # 축 범위를 데이터에 맞게 조정
    plt.axis('equal')
    plt.tight_layout()
    
    # 플롯을 지정된 경로에 저장
    plt.savefig(output_path, dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.close()
    
    print(f"레이블이 포함된 플롯이 저장되었습니다: {output_path}")
    
def _get_angle(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """
    두 점 사이의 각도를 계산합니다.
    
    Args:
        p1: 첫 번째 점 (x1, y1)
        p2: 두 번째 점 (x2, y2)
        
    Returns:
        float: 두 점 사이의 각도 (단위: 도)
    """
    from math import atan2, degrees
    dy = p2[1] - p1[1]
    dx = p2[0] - p1[0]
    return degrees(atan2(dy, dx)) % 360

MIN_STRAIGHT_LENGTH = 5

def get_straight_indices(coords: List[Tuple[float, float]], threshold: int = 25) -> List[Tuple[int, int]]:
    """
    좌표 리스트에서 직선 구간의 인덱스를 찾습니다.

    Args:
        coords: (x, y) 좌표 튜플의 리스트
        threshold: 직선이 아님을 감지하는 각도 임곗값 ( 기본값 : 25° )

    Returns:
        직선 구간의 시작과 끝 인덱스 튜플의 리스트
    """
    if not coords:
        return []

    straight_indices = []
    is_straight = False
    start_index = 0
    
    for i in range(2, len(coords) - 1):
        p1 = coords[i - 2]
        p2 = coords[i - 1]
        p3 = coords[i]
        
        angle1 = _get_angle(p1, p2)
        angle2 = _get_angle(p2, p3)
        
        angle_diff = abs(angle1 - angle2)
        if angle_diff < threshold or angle_diff > (360 - threshold):
            # 직선 구간일 경우 직선으로 간주
            if not is_straight:
                start_index = i - 2
                is_straight = True
        else:
            if is_straight:
                straight_indices.append((start_index, i - 1))
                is_straight = False

    straight_indices = [(start, end) for start, end in straight_indices if end - start >= MIN_STRAIGHT_LENGTH]

    return straight_indices

DEFAULT_OVERLAP_RATIO = 90

def adjust_overlapping_indices(dir_path:str, dst_overlap_ratio:int = 80, threshold: int = 25) -> List[int]:
    """
    디렉토리 내의 이미지 파일에서 GPS 좌표를 읽고, 중복된 좌표를 조정합니다.
    기존 중복 비율인 90%를 기준으로 중복 비율이 src_overlap_ratio가 되도록 하는 이미지의 인덱스를 반환합니다.

    Args:
        dir_path: 이미지 파일들이 있는 디렉토리 경로
        src_overlap_ratio: 중복 비율 (기본값: 80)
        threshold: 직선이 아님을 감지하는 각도 임곗값 (기본값: 25°)

    Returns:
        조정된 인덱스 리스트
    """
    coords = read_coords_from_dir(dir_path)
    if not coords:
        return []

    straight_indices = get_straight_indices(coords, threshold)
    interval = (DEFAULT_OVERLAP_RATIO - dst_overlap_ratio) // 10 + 1
    print(f"조정된 간격: {interval} (기존 중복 비율: {DEFAULT_OVERLAP_RATIO}%, 목표 중복 비율: {dst_overlap_ratio}%)")
    selected_indices = list(range(0, len(straight_indices), interval))
    print(f"선택된 인덱스: {selected_indices}")
    straight_indices = [_range for i, _range in enumerate(straight_indices) if i in selected_indices]
    print(f"직선 구간 인덱스: {straight_indices}")
    result_indices = [list(range(start, end, interval)) for start, end in straight_indices]
    print(f"결과 인덱스: {result_indices}")
    # Flatten the list of lists
    result_indices = [index for sublist in result_indices for index in sublist]
    return result_indices

def adjust_overlapping_files(dir_path: str, dst_overlap_ratio: int = 80, threshold: int = 25) -> List[str]:
    """
    디렉토리 내의 이미지 파일에서 GPS 좌표를 읽고, 중복된 파일을 조정합니다.
    기존 중복 비율인 90%를 기준으로 중복 비율이 dst_overlap_ratio가 되도록 하는 파일의 경로를 반환합니다.

    Args:
        dir_path: 이미지 파일들이 있는 디렉토리 경로
        dst_overlap_ratio: 목표 중복 비율 (기본값: 80)
        threshold: 직선이 아님을 감지하는 각도 임곗값 (기본값: 25°)

    Returns:
        조정된 파일 경로 리스트
    """
    indices = adjust_overlapping_indices(dir_path, dst_overlap_ratio, threshold)
    files = sorted(os.listdir(dir_path))
    return [os.path.join(dir_path, files[i]) for i in indices]


def save_adjusted_overlapping_files(dir_path: str, output_path: str, dst_overlap_ratio: int = 80, threshold: int = 25) -> None:
    """
    디렉토리 내의 이미지 파일에서 GPS 좌표를 읽고, overlap 비율을 조정한 후, 조정된 파일을 지정된 경로에 저장합니다.

    Args:
        dir_path: 이미지 파일들이 있는 디렉토리 경로
        output_path: 조정된 파일이 저장될 경로
        dst_overlap_ratio: 목표 중복 비율 (기본값: 80)
        threshold: 직선이 아님을 감지하는 각도 임곗값 (기본값: 25°)
    """
    adjusted_files = adjust_overlapping_files(dir_path, dst_overlap_ratio, threshold)
    
    if not adjusted_files:
        print("조정된 파일이 없습니다.")
        return
    
    os.makedirs(output_path, exist_ok=True)
    
    for file in adjusted_files:
        filename = os.path.basename(file)
        new_file_path = os.path.join(output_path, filename)
        with open(file, 'rb') as src_file:
            with open(new_file_path, 'wb') as dst_file:
                dst_file.write(src_file.read())
    
    print(f"조정된 파일이 저장되었습니다: {output_path}")
    
    
def main():
    """
    모듈 테스트용 메인 함수
    """
    dir_path = 'path/to/your/image/directory'
    output_path = 'path/to/save/adjusted/files'
    
    try:
        save_adjusted_overlapping_files(dir_path, output_path, dst_overlap_ratio=80, threshold=25)
    except Exception as e:
        print(f"오류 발생: {e}")
        