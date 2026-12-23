import argparse
import time

import cv2
import numpy as np
import tritonclient.grpc as grpcclient
from logging_utils import configure_logging, get_logger
from superpoint import find_triton_model

logger = get_logger(__name__)


def make_input(name, array):
    infer_input = grpcclient.InferInput(name, array.shape, "FP32")
    infer_input.set_data_from_numpy(array)
    return infer_input


class FlexGlue:
    """Matches any detector's keypoints through dense features of both images."""

    def __init__(
        self,
        triton_url,
        descriptor_key="flexglue_descriptor",
        matcher_key="flexglue_matcher",
        model_version="1",
        input_size=512,
        filter_threshold=0.1,
        max_distance_px=3.0,
        min_covisibility=0.0,
    ):
        self.grpc_client = grpcclient.InferenceServerClient(url=triton_url, verbose=False)
        self.descriptor_name = find_triton_model(self.grpc_client, descriptor_key)
        self.matcher_name = find_triton_model(self.grpc_client, matcher_key)
        for key, name in (
            (descriptor_key, self.descriptor_name),
            (matcher_key, self.matcher_name),
        ):
            if name is None:
                raise ValueError(f"Cannot find Triton model containing key: {key}")

        self.model_version = model_version
        self.input_size = input_size
        self.thresholds = {
            "filter_threshold": filter_threshold,
            "max_distance_px": max_distance_px,
            "min_covisibility": min_covisibility,
        }
        logger.info(
            "Start %s and %s from %s", self.descriptor_name, self.matcher_name, triton_url
        )

    def _infer(self, model_name, arrays, output_names):
        response = self.grpc_client.infer(
            model_name=model_name,
            model_version=self.model_version,
            inputs=[make_input(name, array) for name, array in arrays.items()],
            outputs=[grpcclient.InferRequestedOutput(name) for name in output_names],
        )
        return [response.as_numpy(name) for name in output_names]

    def describe(self, image_bgr):
        """Dense features [1, 256, 64, 64] of an image, reusable across its pairs."""
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        resized = cv2.resize(
            rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR
        )
        image = np.ascontiguousarray(resized.transpose(2, 0, 1)[None])
        return self._infer(self.descriptor_name, {"image": image}, ["features"])[0]

    def match(self, features0, features1, kpts0, kpts1, image_shape0, image_shape1):
        """Match keypoints (N, 2), in pixels with the first pixel's center at (0, 0).

        Returns the index into kpts1 of each of kpts0's matches, or -1, their
        scores, and the probability that both images show the same place.
        """
        if len(kpts0) == 0 or len(kpts1) == 0:
            return np.full(len(kpts0), -1), np.zeros(len(kpts0), dtype=np.float32), None

        arrays = {"features0": features0, "features1": features1}
        for i, (kpts, shape) in enumerate(((kpts0, image_shape0), (kpts1, image_shape1))):
            # FlexGlue puts the first pixel's center at (0.5, 0.5).
            arrays[f"kpts{i}"] = np.asarray(kpts, dtype=np.float32)[None] + 0.5
            arrays[f"image_size{i}"] = np.array([[shape[1], shape[0]]], dtype=np.float32)
        for name, value in self.thresholds.items():
            arrays[name] = np.array([value], dtype=np.float32)

        matches, scores, covisibility = self._infer(
            self.matcher_name, arrays, ["matches0", "mscores0", "covisibility_score"]
        )
        return matches[0], scores[0], float(covisibility[0])


def parse_args():
    parser = argparse.ArgumentParser(description="FlexGlue Triton client test")
    parser.add_argument("--triton-url", default="0.0.0.0:8001", help="Triton gRPC endpoint")
    parser.add_argument("--image0", default="assets/notre_dame_1.jpg")
    parser.add_argument("--image1", default="assets/notre_dame_2.jpg")
    parser.add_argument("--output", default=None, help="Optional path of the drawn matches")
    return parser.parse_args()


if __name__ == "__main__":
    from lightglue import draw_matches
    from superpoint import SuperPoint

    args = parse_args()
    configure_logging()

    images = [cv2.imread(path) for path in (args.image0, args.image1)]
    if any(image is None for image in images):
        raise FileNotFoundError(f"Cannot read {args.image0} or {args.image1}")

    superpoint = SuperPoint(args.triton_url)
    flexglue = FlexGlue(args.triton_url)
    kpts0, kpts1 = (superpoint.run(image)[0][0] for image in images)

    t0 = time.time() * 1000
    features0, features1 = (flexglue.describe(image) for image in images)
    t1 = time.time() * 1000
    match_indices, match_scores, covisibility = flexglue.match(
        features0, features1, kpts0, kpts1, images[0].shape, images[1].shape
    )
    t2 = time.time() * 1000
    logger.info("Descriptor used %.3fms for two images, matcher %.3fms", t1 - t0, t2 - t1)

    matched = match_indices >= 0
    logger.info(
        "%d matches of %d and %d keypoints, covisibility %.3f",
        matched.sum(), len(kpts0), len(kpts1), covisibility,
    )
    if matched.sum() >= 8:
        _, inliers = cv2.findFundamentalMat(
            kpts0[matched], kpts1[match_indices[matched]], cv2.USAC_MAGSAC, 2.0
        )
        logger.info("%d matches fit one epipolar geometry", 0 if inliers is None else inliers.sum())
    if args.output:
        cv2.imwrite(
            args.output,
            draw_matches(images[0], images[1], kpts0, kpts1, match_indices, match_scores),
        )
        logger.info("Saved matches to %s", args.output)
