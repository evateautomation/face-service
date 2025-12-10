import io
import os
import json
from typing import Dict, List

from flask import Flask, request, jsonify
import face_recognition
import numpy as np

app = Flask(__name__)

# ---- CONFIG ----
DATA_DIR = os.getenv("DATA_DIR", "data")  # where encodings are stored
ENCODINGS_PATH = os.path.join(DATA_DIR, "encodings.json")
DEFAULT_THRESHOLD = float(os.getenv("DEFAULT_THRESHOLD", "0.6"))  # can be overridden per request

# person_id -> List[np.ndarray]
people_encodings: Dict[str, List[np.ndarray]] = {}


def ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


def load_encodings():
    """Load encodings from JSON file into memory."""
    global people_encodings
    ensure_data_dir()
    if not os.path.exists(ENCODINGS_PATH):
        people_encodings = {}
        return

    with open(ENCODINGS_PATH, "r") as f:
        raw = json.load(f)

    # Convert back to numpy arrays
    people_encodings = {
        person_id: [np.array(enc, dtype="float32") for enc in enc_list]
        for person_id, enc_list in raw.items()
    }
    print(f"Loaded encodings for {len(people_encodings)} people.")


def save_encodings():
    """Save encodings from memory to JSON file."""
    ensure_data_dir()
    raw = {
        person_id: [enc.tolist() for enc in enc_list]
        for person_id, enc_list in people_encodings.items()
    }
    with open(ENCODINGS_PATH, "w") as f:
        json.dump(raw, f)
    print(f"Saved encodings for {len(people_encodings)} people.")


def encode_face_from_file(file_storage):
    """Read image from Werkzeug FileStorage, return first face encoding or None."""
    img_bytes = file_storage.read()
    img = face_recognition.load_image_file(io.BytesIO(img_bytes))
    encodings = face_recognition.face_encodings(img)

    if not encodings:
        return None
    return encodings[0]  # take first face


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


@app.route("/persons", methods=["GET"])
def list_persons():
    """List all persons and how many encodings each has."""
    return jsonify({
        "people": [
            {"person_id": pid, "faces": len(enc_list)}
            for pid, enc_list in people_encodings.items()
        ]
    }), 200


@app.route("/persons/<person_id>/faces", methods=["POST"])
def add_face(person_id):
    """
    Add a face image for a person.

    Expects multipart/form-data:
      - image: file

    Creates the person if not existing.
    """
    try:
        if "image" not in request.files:
            return jsonify({"success": False, "reason": "image_file_missing"}), 400

        file = request.files["image"]
        encoding = encode_face_from_file(file)

        if encoding is None:
            return jsonify({
                "success": False,
                "reason": "no_face_detected_in_image"
            }), 200

        if person_id not in people_encodings:
            people_encodings[person_id] = []

        people_encodings[person_id].append(encoding)
        save_encodings()

        return jsonify({
            "success": True,
            "person_id": person_id,
            "faces_stored": len(people_encodings[person_id]),
            "reason": "face_added"
        }), 200

    except Exception as e:
        return jsonify({"success": False, "reason": f"error: {str(e)}"}), 500


@app.route("/persons/<person_id>", methods=["DELETE"])
def delete_person(person_id):
    """
    Delete all encodings for a person.
    """
    try:
        if person_id not in people_encodings:
            return jsonify({"success": False, "reason": "person_not_found"}), 404

        del people_encodings[person_id]
        save_encodings()

        return jsonify({
            "success": True,
            "person_id": person_id,
            "reason": "person_deleted"
        }), 200
    except Exception as e:
        return jsonify({"success": False, "reason": f"error: {str(e)}"}), 500


@app.route("/match", methods=["POST"])
def match():
    """
    Match a candidate image against one person or all persons.

    Expects multipart/form-data:
      - candidate: image file (required)
      - person_id: optional text field, if provided matches only against this person
      - threshold: optional text/number, overrides default threshold

    Response example:
    {
      "threshold_used": 0.6,
      "face_count": 1,
      "matches": [
        {"person_id": "alice", "distance": 0.42}
      ],
      "best_match": {"person_id": "alice", "distance": 0.42},
      "reason": "ok"
    }
    """
    try:
        if "candidate" not in request.files:
            return jsonify({"reason": "candidate_file_missing"}), 400

        if not people_encodings:
            return jsonify({
                "threshold_used": None,
                "face_count": 0,
                "matches": [],
                "best_match": None,
                "reason": "no_reference_faces_loaded"
            }), 200

        candidate_file = request.files["candidate"]
        img_bytes = candidate_file.read()
        img = face_recognition.load_image_file(io.BytesIO(img_bytes))
        candidate_encodings = face_recognition.face_encodings(img)

        if not candidate_encodings:
            return jsonify({
                "threshold_used": None,
                "face_count": 0,
                "matches": [],
                "best_match": None,
                "reason": "no_face_detected"
            }), 200

        # Determine threshold
        threshold_str = request.form.get("threshold")
        if threshold_str is not None:
            try:
                threshold = float(threshold_str)
            except ValueError:
                threshold = DEFAULT_THRESHOLD
        else:
            threshold = DEFAULT_THRESHOLD

        # Limit to specific person if requested
        filter_person_id = request.form.get("person_id")
        person_ids = (
            [filter_person_id]
            if filter_person_id
            else list(people_encodings.keys())
        )

        all_matches = []

        # For now, we only use the first face in candidate image for simplicity
        candidate_encoding = candidate_encodings[0]

        for pid in person_ids:
            enc_list = people_encodings.get(pid, [])
            if not enc_list:
                continue

            # Compute distance to each stored encoding for that person, take min
            distances = face_recognition.face_distance(enc_list, candidate_encoding)
            min_distance = float(np.min(distances))

            if min_distance < threshold:
                all_matches.append({
                    "person_id": pid,
                    "distance": min_distance
                })

        best_match = None
        if all_matches:
            best_match = min(all_matches, key=lambda m: m["distance"])

        return jsonify({
            "threshold_used": threshold,
            "face_count": len(candidate_encodings),
            "matches": sorted(all_matches, key=lambda m: m["distance"]),
            "best_match": best_match,
            "reason": "ok"
        }), 200

    except Exception as e:
        return jsonify({
            "threshold_used": None,
            "face_count": 0,
            "matches": [],
            "best_match": None,
            "reason": f"error: {str(e)}"
        }), 500


if __name__ == "__main__":
    ensure_data_dir()
    load_encodings()
    app.run(host="0.0.0.0", port=5000)
