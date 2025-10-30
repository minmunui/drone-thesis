import os
import random
import rasterio
import numpy as np
from PIL import Image
from rasterio.windows import from_bounds

def calculate_black_ratio(img_array: np.ndarray, threshold: int = 1) -> float:
    """
    이미지 배열에서 검은색 픽셀의 비율을 계산합니다.
    
    Args:
        img_array (np.ndarray): 이미지 배열 (H, W, C)
        threshold (int): 검은색으로 간주할 픽셀 값의 임계값
    
    Returns:
        float: 검은색 픽셀의 비율 (0.0 ~ 1.0)
    """
    # RGB 3개 채널 모두가 임계값 이하인 픽셀을 검은색으로 간주
    black_pixels = np.all(img_array <= threshold, axis=-1)
    total_pixels = img_array.shape[0] * img_array.shape[1]
    black_ratio = np.sum(black_pixels) / total_pixels
    return black_ratio

def crop_tif(src_paths: list[str], crop_size: tuple[int, int] = (512, 512), n_crop: int = 1) -> list[list[Image.Image]]:
    """
    여러 GeoTIFF 파일에서 공통된 GPS 영역을 무작위로 크롭하여 Pillow 이미지의 리스트를 반환합니다.

    Args:
        src_paths (list[str]): 크롭할 원본 .tiff 파일 경로 리스트.
        crop_size (tuple[int, int]): 크롭할 이미지의 크기 (너비, 높이) in pixels.
        n_crop (int): 추출할 무작위 크롭 영역의 개수.
    
    Returns:
        list[list[Image.Image]]: 크롭된 이미지의 리스트. 각 내부 리스트는 각 원본 파일에서 크롭된 이미지들을 포함합니다. 예) [[img1_file1_1st_crop, img1_file1_1st_crop, ...], [img1_file2, img2_file2, ...], ...]
    """
    
    if not src_paths:
        print("오류: 입력된 파일 경로가 없습니다.")
        return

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
    
    # 크롭된 이미지들을 저장할 리스트 초기화
    results = [ [] for _ in src_paths ]
    
    # 무작위 크롭 영역을 n_crop만큼 반복
    for i in range(n_crop):
        max_retries = 20  # 최대 재시도 횟수
        retry_count = 0
        valid_crop_found = False
        
        while retry_count < max_retries and not valid_crop_found:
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

            print(f"\n{i+1}/{n_crop}번째 크롭 진행 중... (시도: {retry_count+1}, 영역: {crop_bounds})")

            # 모든 소스 이미지에서 검은색 비율 검사
            cropped_images = []
            all_images_valid = True
            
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
                    
                    # 검은색 비율 검사
                    black_ratio = calculate_black_ratio(img_array)
                    if black_ratio >= 0.15:  # 25% 이상이 검은색이면 무효
                        print(f"  {os.path.basename(src_path)}: 검은색 비율 {black_ratio:.2%} (25% 초과) - 재시도 필요")
                        all_images_valid = False
                        break
                    else:
                        print(f"  {os.path.basename(src_path)}: 검은색 비율 {black_ratio:.2%} - 유효")
                    
                    # 배열을 이미지로 변환
                    img = Image.fromarray(img_array)
                    cropped_images.append((src_path, img))
            
            if all_images_valid:
                # 모든 이미지가 유효하면 결과에 저장
                for j, (src_path, img) in enumerate(cropped_images):
                    results[j].append(img)
                    print(f"  {os.path.basename(src_path)} 크롭 완료 - 저장된 이미지 개수: {len(results[j])}")
                valid_crop_found = True
            else:
                retry_count += 1
                if retry_count < max_retries:
                    print(f"  재시도 {retry_count+1}/{max_retries}...")
        
        if not valid_crop_found:
            print(f"경고: {max_retries}회 재시도 후에도 유효한 크롭 영역을 찾지 못했습니다. {i+1}번째 크롭을 건너뜁니다.")

    return results
