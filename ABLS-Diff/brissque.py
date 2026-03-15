import os
import glob

import cv2
from skimage import io
import numpy as np
import brisque

# NIQE计算（使用现有工具包或者自行实现）
from skimage import img_as_ubyte
import scipy.stats as stats



def calculate_niqe(image):
    """
    Placeholder function to calculate NIQE (Natural Image Quality Evaluator).
    :param image: The input image as a numpy array (H x W x C)
    :return: NIQE score
    """
    # Here we use a very simple metric for demonstration, in practice you would need a more sophisticated method
    image = img_as_ubyte(image) / 255.0
    mu = np.mean(image)
    sigma = np.std(image)
    return np.linalg.norm(mu) + np.linalg.norm(sigma)


def calculate_brisque(image):
    """
    Calculates the BRISQUE (Blind/Referenceless Image Spatial Quality Evaluator) score.
    :param image: Input image as a numpy array
    :return: BRISQUE score
    """
    brisque_calculator = brisque.BRISQUE()
    # 计算 BRISQUE 得分
    return brisque_calculator.score(image)


def process_images_in_folder(folder_path):
    # 获取文件夹内所有图片路径
    image_files = glob.glob(os.path.join(folder_path, '*.*'))

    niqe_scores = []
    brisque_scores = []

    # 逐一处理每张图像
    for img_path in image_files:
        try:
            # 读取图像
            image = io.imread(img_path)

            # image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
            # 计算NIQE和BRISQUE分数
            niqe_score = calculate_niqe(image)
            brisque_score = calculate_brisque(image)

            niqe_scores.append(niqe_score)
            brisque_scores.append(brisque_score)

            print(f"Processed {img_path} | NIQE: {niqe_score:.3f}, BRISQUE: {brisque_score:.3f}")
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue

    # 计算平均NIQE和BRISQUE分数
    avg_niqe = np.mean(niqe_scores)
    avg_brisque = np.mean(brisque_scores)

    return avg_niqe, avg_brisque


if __name__ == "__main__":
    folder_path = r'E:\低光增强相关文献代码\znn paper\ABLS-LLIE\ABLS-LLIE\experiments\test_unpaired_260228_212337\results'
    avg_niqe, avg_brisque = process_images_in_folder(folder_path)
    print(f"\nAverage NIQE: {avg_niqe:.3f}")
    print(f"Average BRISQUE: {avg_brisque:.3f}")