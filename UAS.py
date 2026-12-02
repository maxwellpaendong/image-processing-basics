# Ray Simbolon                  2205551064
# I Gede Erwan Widi Separsa     2205551044
# Maxwell Rafael Paendong       2205551039

import cv2
import numpy as np

asli = cv2.imread('swiper2.jpg', cv2.IMREAD_GRAYSCALE)
# ORIGINAL = (5760, 3240)
# Pacuan Gambar Yang Di Pixelasi    (note(0.5 x ORI)    = 2880, 1620)
#                                   (note(0.25 x ORI)   = 1440, 810 )
#                                   (note(0.167 x ORI)  = 960 , 540 )
#                                   (note(0.125 x ORI)  = 720 , 405 )
#                                   (note(0.083 x ORI)  = 480 , 270 )
#                                   (note(0.031 x ORI)  = 176 , 99  )*
citra2880 = cv2.resize(asli, (2880, 1620))
citra1440 = cv2.resize(asli, (1440, 810))
citra960 = cv2.resize(asli, (960, 540))
citra720 = cv2.resize(asli, (720, 405))
citra480 = cv2.resize(asli, (480, 270))
citra176 = cv2.resize(asli, (176, 99))

# cv2.namedWindow("UAS", cv2.WINDOW_NORMAL)
# cv2.resizeWindow("UAS", 720, 405)
# cv2.imshow("UAS", citra)
# cv2.waitKey(0)
# cv2.destroyAllWindows()


#==============================================================================================================================================#


# Nested Loops
def convolve(image, kernel):
    img_height, img_width = image.shape
    kernel_height, kernel_width = kernel.shape
    result = np.zeros_like(image)

    for i in range(img_height):
        for j in range(img_width):
            for m in range(kernel_height):
                for n in range(kernel_width):
                    ii = i - kernel_height // 2 + m
                    jj = j - kernel_width // 2 + n
                    if 0 <= ii < img_height and 0 <= jj < img_width:
                        result[i, j] += image[ii, jj] * kernel[m, n]
    return result;


def padding_convolve(image, kernel):
    img_height, img_width = image.shape
    kernel_height, kernel_width = kernel.shape
    pad_height = kernel_height // 2
    pad_width = kernel_width // 2

    # Zero-padding pada citra
    padded_image = np.pad(image, ((pad_height, pad_height), (pad_width, pad_width)), mode='constant')

    result = np.zeros_like(image)

    for i in range(img_height):
        for j in range(img_width):
            for m in range(kernel_height):
                for n in range(kernel_width):
                    ii = i + m - pad_height
                    jj = j + n - pad_width
                    result[i, j] += padded_image[ii, jj] * kernel[m, n]

    return result


def robert_edge_detection(image):
    # Matriks Robert
    G_x = np.array([[1, 0], [0, -1]])
    G_y = np.array([[0, -1], [1, 0]])

    # Operasi Konvolusi
    gradient_x = convolve(image, G_x)
    gradient_y = convolve(image, G_y)
    # gradient_x = cv2.filter2D(image, -1, G_x)
    # gradient_y = cv2.filter2D(image, -1, G_y)

    # Menggabungkan Nilai CItra Hasil Konvolusi
    result = np.sqrt(gradient_x**2 + gradient_y**2)
    result_robert = result.astype(np.uint8)

    cv2.namedWindow("Deteksi Tepi Robert", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Deteksi Tepi Robert", 720, 405)
    cv2.imshow("Deteksi Tepi Robert", result_robert)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
# robert_edge_detection(citra960)


def sobel_edge_detection(image):
    G_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    G_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    result = np.sqrt(G_x**2 + G_y**2)

    # Matriks Sobel
    G_x = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]])

    G_y = np.array([[-1, -2, -1],
                    [0, 0, 0],
                    [1, 2, 1]])

    # gradient_x = padding_convolve(image, G_x)
    # gradient_y = padding_convolve(image, G_y)

    # result = np.sqrt(gradient_x**2 + gradient_y**2)
    result_sobel = result.astype(np.uint8)

    cv2.namedWindow("Deteksi Tepi Sobel", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Deteksi Tepi Sobel", 720, 405)
    cv2.imshow("Deteksi Tepi Sobel", result_sobel)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
# sobel_edge_detection(citra960)
    

def gaussian_smoothing(image):
    # Mask Gaussian 
    G = np.array([[1, 2, 1],
                  [2, 4, 2],
                  [1, 2, 1]])
    
    # G = np.array([[1, 1, 1],
    #               [1, 1, 1],
    #               [1, 1, 1]])

    # Normalisasi mask
    G = G / np.sum(G)

    smoothed_image = padding_convolve(image, G)

    result = smoothed_image.astype(np.uint8)

    cv2.namedWindow("Penghalusan Citra Gaussian", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Penghalusan Citra Gaussian", 720, 405)
    cv2.imshow("Penghalusan Citra Gaussian", result)
    # cv2.imshow("Sebelum Penghalusan Citra", citra960)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
# gaussian_smoothing(citra960)
    

def laplacian_sharpening(image, a):
    # Mask Laplacian untuk penajaman citra
    L = np.array([[0, -a, 0],
                  [-a, 1+4*a , -a],
                  [0, -a, 0]])

    sharpened_image = padding_convolve(image, L)

    result = sharpened_image.astype(np.uint8)

    cv2.namedWindow("Penajaman Citra Laplacian", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Penajaman Citra Laplacian", 720, 405)
    cv2.imshow("Penajaman Citra Laplacian", result)
    # cv2.imshow("Sebelum Penajaman Citra", citra720)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
# laplacian_sharpening(citra1440, 1)
    

def reduce_noise_median_filter(image, filter_size):
    img_height, img_width = image.shape
    result = np.zeros_like(image)

    for i in range(img_height):
        for j in range(img_width):
            # Ambil nilai piksel dalam wilayah filter
            neighbors = []
            for m in range(-filter_size // 2, filter_size // 2 + 1):
                for n in range(-filter_size // 2, filter_size // 2 + 1):
                    ii = i + m
                    jj = j + n
                    if 0 <= ii < img_height and 0 <= jj < img_width:
                        neighbors.append(image[ii, jj])

            # Ganti nilai piksel dengan nilai median
            result[i, j] = np.median(neighbors)

    cv2.namedWindow("Reduksi Noise", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Reduksi Noise", 720, 405)
    cv2.imshow("Reduksi Noise", result)
    # cv2.imshow("Sebelum Reduksi Noise", citra720)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Note :
    # filter_size = 3 (wilayah 3x3)
    # filter_size = 5 (wilayah 5x5)
    # filter_size = 7 (wilayah 7x7)
# reduce_noise_median_filter(citra960, 7)


def emboss_effect(image, b):
    # Mask emboss
    # E = np.array([[-2, -1, 0],
    #               [-1,  1, 1],
    #               [ 0,  1, 2]])
    
    E_kiri = np.array([ [-b, 0, b],
                        [-b, 1, b],
                        [-b, 0, b]])
    
    E_kanan_atas = np.array([   [0, -b, -b],
                                [b, 1, -b],
                                [b, b, 0]])

    # embossed_image = padding_convolve(image, E)
    embossed_image_1 = padding_convolve(image, E_kiri)
    embossed_image_2 = padding_convolve(image, E_kanan_atas)

    # result = embossed_image.astype(np.uint8)
    result_kiri = embossed_image_1.astype(np.uint8)
    result_kanan_atas = embossed_image_2.astype(np.uint8)

    cv2.namedWindow("Efek Emboss dari Arah Kiri", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Efek Emboss dari Arah Kiri", 720, 405)
    cv2.imshow("Efek Emboss dari Arah Kiri", result_kiri)
    cv2.namedWindow("Efek Emboss dari Arah Kana Atas", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Efek Emboss dari Arah Kana Atas", 720, 405)
    cv2.imshow("Efek Emboss dari Arah Kana Atas", result_kanan_atas)
    cv2.imshow("Sebelum Efek Emboss", citra720)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
# emboss_effect(citra2880, 2)