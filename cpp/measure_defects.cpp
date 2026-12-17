// Measure every defect in a binary mask in millimetres: the C++ twin of sdi/measure.py.
//
//   cmake -S cpp -B cpp/build && cmake --build cpp/build
//   cpp/build/measure_defects mask.png [mm_per_px] [min_area_px]
//
// Prints one CSV row per defect, largest first. tests/test_cpp.py checks that the numbers match
// sdi/measure.py on the same mask.
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct Defect {
    double area_mm2, length_mm, width_mm, x_mm, y_mm;
    int area_px;
};

// Each connected region (8-connectivity) of at least min_area_px pixels is one defect; smaller ones are noise.
std::vector<Defect> measure_defects(const cv::Mat& mask, double mm_per_px, int min_area_px = 10) {
    cv::Mat binary = mask > 0;  // 0 or 255, 8-bit
    cv::Mat labels, stats, centroids;
    int count = cv::connectedComponentsWithStats(binary, labels, stats, centroids, 8);
    std::vector<Defect> defects;
    for (int i = 1; i < count; ++i) {  // label 0 is the background
        int area = stats.at<int>(i, cv::CC_STAT_AREA);
        if (area < min_area_px) continue;
        std::vector<cv::Point> pixels;
        cv::findNonZero(labels == i, pixels);
        cv::RotatedRect box = cv::minAreaRect(pixels);
        // minAreaRect spans pixel centres, so a row of n pixels measures n - 1: add one pixel.
        double length = std::max(box.size.width, box.size.height) + 1.0;
        double width = std::min(box.size.width, box.size.height) + 1.0;
        defects.push_back({area * mm_per_px * mm_per_px, length * mm_per_px, width * mm_per_px,
                           (centroids.at<double>(i, 0) + 0.5) * mm_per_px,
                           (centroids.at<double>(i, 1) + 0.5) * mm_per_px, area});
    }
    // Largest first; stable, so equal areas keep their label order, as Python's sorted() does.
    std::stable_sort(defects.begin(), defects.end(),
                     [](const Defect& a, const Defect& b) { return a.area_px > b.area_px; });
    return defects;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s mask.png [mm_per_px] [min_area_px]\n", argv[0]);
        return 1;
    }
    cv::Mat mask = cv::imread(argv[1], cv::IMREAD_GRAYSCALE);
    if (mask.empty()) {
        std::fprintf(stderr, "cannot read %s\n", argv[1]);
        return 1;
    }
    double mm_per_px = argc > 2 ? std::atof(argv[2]) : 0.1;
    int min_area_px = argc > 3 ? std::atoi(argv[3]) : 10;
    std::printf("area_mm2,length_mm,width_mm,x_mm,y_mm,area_px\n");
    for (const Defect& d : measure_defects(mask, mm_per_px, min_area_px)) {
        std::printf("%.6f,%.6f,%.6f,%.6f,%.6f,%d\n", d.area_mm2, d.length_mm, d.width_mm, d.x_mm, d.y_mm, d.area_px);
    }
    return 0;
}
