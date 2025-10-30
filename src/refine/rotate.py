import os
import cv2
import numpy as np
from PIL import Image

from src.coord import read_coords_from_dir

ROTATE_COMPENSATION = 7  # 회전 보정 각도
Image.MAX_IMAGE_PIXELS = None  # PIL 이미지 크기 제한 해제


def get_densest_direction(dir_path:str) -> float:
    """
    주어진 디렉토리에서 좌표를 읽고, 각 좌표 쌍 사이의 방향을 계산하여 가장 빈번한 방향을 반환합니다.

    Args:
        dir_path (str): 좌표가 저장된 디렉토리 경로

    Returns:
        float: 가장 빈번한 방향 (0~179도 범위)
    """
    coords = read_coords_from_dir(dir_path)
    directions = []
    for idx in range(len(coords) - 1):
        # 위도 y와 경도 x를 사용하여 방향 계산
        y1, x1 = coords[idx]
        y2, x2 = coords[idx + 1]
        slope = (y2 - y1) / (x2 - x1) if (x2 - x1) != 0 else float('inf')
        direction = np.arctan(slope) * 180 / np.pi
        print(f"Direction from {coords[idx]} to {coords[idx + 1]}: {direction:.2f} degrees")
        if direction < 0:
            direction += 180
        directions.append(float(direction))
        
    dir_count = [0] * 180
    for direction in directions:
        dir_index = int(direction) % 180
        dir_count[dir_index] += 1
    
    max_dir = np.argmax(dir_count) - 1
    return max_dir


def rotate_image(src_image: str, angle: float) -> Image:
    """
    주어진 이미지 파일을 지정된 각도로 회전하고, 회전된 이미지를 반환합니다.
    Args:
        src_image (str): 원본 이미지 파일 경로
        angle (float): 회전할 각도 (0~179도 범위)
    Returns:
        Image: 회전된 이미지 객체
    """
    # 이미지 읽기
    image = Image.open(src_image)
    if image is None:
        print(f"오류: '{src_image}' 파일을 열 수 없습니다.")
        return

    # 이미지 회전
    rotated = image.rotate(angle, expand=True)
    return rotated


def align_image(target_image: str, src_path: str) -> Image:
    """
    타겟 이미지와 소스 이미지의 방향을 맞추고, 소스 이미지를 회전합니다.
    
    Args:
        target_image (str): 회전할 타겟 이미지 파일 경로
        src_image (str): gps 좌표를 포함한 이미지들이 존재하는 디렉토리 경로
    Returns:
        Image: 회전된 이미지 객체
    """
    # 타겟 이미지에서 가장 빈번한 방향 계산
    target_angle = get_densest_direction(src_path)
    
    # 소스 이미지 회전
    rotated_image = rotate_image(target_image, -target_angle-ROTATE_COMPENSATION)
    return rotated_image
    
    
def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="이미지 회전 및 정렬")
    parser.add_argument("src_dir", type=str, help="이미지들이 저장된 디렉토리 경로")
    args = parser.parse_args()
    
    file_list = os.listdir(args.src_dir)
    for file_name in file_list:
        for angle in [15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165]:
            src_image_path = os.path.join(args.src_dir, file_name)
            dst_image_path = os.path.join(args.src_dir, f"{file_name.split('.')[0]}_rotated_{angle}.jpg")
            rotated_image = rotate_image(src_image_path, angle)
            if rotated_image:
                rotated_image.save(dst_image_path)
                print(f"회전된 이미지가 '{dst_image_path}'(으)로 저장되었습니다.")
                
if __name__ == "__main__":
    main()