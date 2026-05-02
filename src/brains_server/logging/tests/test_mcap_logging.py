import numpy as np

from brains_server.logging.log_reader import make_log_reader
from brains_server.logging.log_writer import make_log_writer
from lightberry.v1 import cloud_interface_pb2


def test_mcap_roundtrip_audio_video_protobuf(tmp_path) -> None:
    log_path = tmp_path / "session.mcap"
    create_session_request = cloud_interface_pb2.CreateSessionRequest(api_key="abc123")

    audio_data_1 = np.array([1], dtype=np.int16)
    audio_data_2 = np.array([2, 2], dtype=np.int16)
    audio_data_3 = np.array([3, 3, 3], dtype=np.int16)

    with make_log_writer(log_path) as log_writer:
        log_writer.write_create_session_request(create_session_request, timestamp_ns=1_000)
        log_writer.write_input_audio(audio_data_1, timestamp_ns=1_000)
        log_writer.write_input_audio(audio_data_2, timestamp_ns=2_000)
        log_writer.write_input_audio(audio_data_3, timestamp_ns=3_000)

    with make_log_reader(log_path) as log_reader:
        input_audio_messages = list(log_reader.iter_messages())

        assert len(input_audio_messages) == 4
        assert input_audio_messages[0].decoded_message == create_session_request

        assert np.array_equal(input_audio_messages[1].decoded_message, audio_data_1)
        assert input_audio_messages[1].message.publish_time == 1_000
        assert np.array_equal(input_audio_messages[2].decoded_message, audio_data_2)
        assert input_audio_messages[2].message.publish_time == 2_000
        assert np.array_equal(input_audio_messages[3].decoded_message, audio_data_3)
        assert input_audio_messages[3].message.publish_time == 3_000


def test_get_create_session_request(tmp_path) -> None:
    log_path = tmp_path / "session.mcap"
    create_session_request = cloud_interface_pb2.CreateSessionRequest(api_key="abc123")

    audio_data_1 = np.array([1], dtype=np.int16)

    with make_log_writer(log_path) as log_writer:
        log_writer.write_input_audio(audio_data_1, timestamp_ns=1_000)

    with make_log_reader(log_path) as log_reader:
        assert log_reader.get_create_session_request() is None

    with make_log_writer(log_path) as log_writer:
        log_writer.write_input_audio(audio_data_1, timestamp_ns=1_000)
        log_writer.write_create_session_request(create_session_request, timestamp_ns=2_000)

    with make_log_reader(log_path) as log_reader:
        assert log_reader.get_create_session_request() == create_session_request
