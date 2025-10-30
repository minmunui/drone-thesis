import os
import random
import rasterio
import numpy as np
from PIL import Image
from rasterio.windows import from_bounds

def get_crop_tif(src_paths: list[str], crop_size: tuple[int, int], n_crop: int, output_dir: str = None):
    """
    여러 GeoTIFF 파일에서 공통된 GPS 영역을 무작위로 크롭하여 JPEG로 저장합니다.

    Args:
        src_paths (list[str]): 크롭할 원본 .tiff 파일 경로 리스트.
        crop_size (tuple[int, int]): 크롭할 이미지의 크기 (너비, 높이) in pixels.
        n_crop (int): 추출할 무작위 크롭 영역의 개수.
    """
    if not src_paths:
        print("오류: 입력된 파일 경로가 없습니다.")
        return

    try:
        # --- 1. 모든 이미지에서 공통으로 겹치는 영역(bounding box) 찾기 ---
        common_bounds = None
        crs = None
        transform = None

        for path in src_paths:
            with rasterio.open(path) as src:
                if common_bounds is None:
                    # 첫 번째 파일의 정보로 초기화
                    common_bounds = src.bounds
                    crs = src.crs
                    transform = src.transform
                else:
                    # 다른 좌표계의 파일이 있다면 오류 발생
                    if src.crs != crs:
                        raise ValueError("모든 입력 TIFF 파일은 동일한 좌표계(CRS)를 가져야 합니다.")
                    
                    # 현재 공통 영역과 새 파일의 영역을 비교하여 겹치는 부분만 남김
                    b = src.bounds
                    common_bounds = (
                        max(common_bounds[0], b.left),    # left
                        max(common_bounds[1], b.bottom),  # bottom
                        min(common_bounds[2], b.right),   # right
                        min(common_bounds[3], b.top)      # top
                    )
        
        # 겹치는 영역이 유효한지 확인
        if common_bounds[0] >= common_bounds[2] or common_bounds[1] >= common_bounds[3]:
            print("오류: 모든 이미지가 공통으로 겹치는 영역이 없습니다.")
            return

        print(f"공통 영역(CRS: {crs.to_string()})을 찾았습니다: {common_bounds}")

        # --- 2. 겹치는 영역 내에서 무작위 위치 선정 및 크롭 ---
        crop_width_geo = crop_size[0] * transform.a
        crop_height_geo = crop_size[1] * abs(transform.e)

        # 무작위 위치를 선택할 수 있는 유효 범위 계산
        x_min_range = common_bounds[0]
        x_max_range = common_bounds[2] - crop_width_geo
        y_min_range = common_bounds[1] + crop_height_geo
        y_max_range = common_bounds[3]

        if x_min_range >= x_max_range or y_min_range >= y_max_range:
            print("오류: 겹치는 영역이 너무 작아 지정된 크기로 크롭할 수 없습니다.")
            return

        for i in range(n_crop):
            # 무작위 크롭 영역의 좌상단 좌표 생성
            rand_left = random.uniform(x_min_range, x_max_range)
            rand_top = random.uniform(y_min_range, y_max_range)

            # 크롭할 영역의 전체 지리적 경계 설정
            crop_bounds = (
                rand_left, 
                rand_top - crop_height_geo, 
                rand_left + crop_width_geo, 
                rand_top
            )

            print(f"\n{i+1}/{n_crop}번째 크롭 진행 중... (영역: {crop_bounds})")

            # --- 3. 각 원본 이미지에서 해당 영역 크롭 및 저장 ---
            for src_path in src_paths:
                with rasterio.open(src_path) as src:
                    # 지리적 경계를 픽셀 창(window)으로 변환
                    crop_window = from_bounds(*crop_bounds, src.transform)

                    # 창(window)을 사용하여 데이터 읽기
                    cropped_data = src.read(window=crop_window)

                    # JPEG로 저장하기 위해 데이터 형태 변경 (C, H, W) -> (H, W, C)
                    # RGB 3개 채널만 사용
                    if cropped_data.shape[0] > 3:
                        cropped_data = cropped_data[:3, :, :]
                    
                    img_array = np.moveaxis(cropped_data, 0, -1)
                    
                    # 배열을 이미지로 변환
                    img = Image.fromarray(img_array)

                    # 저장할 파일 이름 설정
                    if output_dir is None:
                        base_name = os.path.basename(src_path)
                        name_without_ext = os.path.splitext(base_name)[0]
                        output_filename = f"crop_{name_without_ext}_{i+1}.jpg"
                    else:
                        os.makedirs(output_dir, exist_ok=True)
                        base_name = src_path.replace("\\", "-").replace("/", "-").replace(":", "")
                        output_filename = os.path.join(output_dir, f"crop_{base_name}_{i+1}.jpg")
                    # 파일 저장
                    print(f"{i+1}번재 {src_path} 크롭 저장 중 -> {output_filename}")
                    img.save(output_filename, 'JPEG')
                    print(f"  -> 저장 완료: {output_filename}")

    except Exception as e:
        print(f"작업 중 오류가 발생했습니다: {e}")

import argparse

if __name__ == '__main__':
    # 분석할 TIFF 파일 목록
    args = argparse.ArgumentParser(description="GeoTIFF 파일에서 공통 영역을 크롭하여 JPEG로 저장합니다.")
    args.add_argument(
        '--src_paths', 
        type=str, 
        nargs='+', 
        required=True, 
        help="크롭할 원본 .tiff 파일 경로 리스트 (공백으로 구분)"
    )
    args.add_argument(
        '--crop_size', 
        type=int, 
        nargs=2, 
        required=True, 
        help="크롭할 이미지의 크기 (너비, 높이) in pixels"
    )
    args.add_argument(
        '--n_crop', 
        type=int, 
        default=1, 
        help="추출할 무작위 크롭 영역의 개수 (기본값: 1)"
    )
    parsed_args = args.parse_args()
    tiff_files = parsed_args.src_paths
    crop_size = tuple(parsed_args.crop_size)
    n_crop = parsed_args.n_crop
    print(f"크롭할 TIFF 파일: {tiff_files}")
    print(f"크롭 크기: {crop_size}, 크롭 개수: {n_crop}")
    # 크롭 함수 호출
    if not tiff_files:
        print("오류: TIFF 파일 경로가 제공되지 않았습니다.")
        exit(1)
    
    get_crop_tif(tiff_files, crop_size, n_crop)
    print("크롭 작업이 완료되었습니다.")
    