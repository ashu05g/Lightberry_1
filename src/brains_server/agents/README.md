# Agents

## Thinking Agent

```mermaid
flowchart TD
    system_input__audio_input[audio_input]@{ shape: stadium }
    system_input__image_input[image_input]@{ shape: stadium }
    system_input__message_from_robot[message_from_robot]@{ shape: stadium }
    system_output__audio_output[audio_output]@{ shape: stadium }
    system_output__message_to_robot[message_to_robot]@{ shape: stadium }
    subgraph detection_enrichment
        detection_enrichment__doc["`**DetectionEnrichmentTask**`"]@{ shape: text }
        detection_enrichment__enrich_detections["enrich_detections"]
    end
    subgraph gaze_engagement
        gaze_engagement__doc["`**GazeEngagementTask**`"]@{ shape: text }
        gaze_engagement__process_scene_description["process_scene_description"]
    end
    subgraph image_detection_aligner
        image_detection_aligner__doc["`**ImageDetectionAlignerTask**`"]@{ shape: text }
        image_detection_aligner__process_image["process_image"]
        image_detection_aligner__process_scene_description["process_scene_description"]
    end
    subgraph motor_cortex
        motor_cortex__doc["`**MotorCortexTask**`"]@{ shape: text }
        motor_cortex__handle_action_request["handle_action_request"]
        motor_cortex__process_tool_call_result["process_tool_call_result"]
    end
    subgraph output_gate
        output_gate__doc["`**OutputGateTask**`"]@{ shape: text }
        output_gate__drain_audio_and_actions["drain_audio_and_actions (timer)"]
        output_gate__on_response_decision["on_response_decision"]
        output_gate__store_audio["store_audio"]
        output_gate__store_verbal_response_done["store_verbal_response_done"]
    end
    subgraph person_recognition
        person_recognition__doc["`**PersonRecognitionTask**`"]@{ shape: text }
        person_recognition__process_aligned_image["process_aligned_image"]
    end
    subgraph robot_health
        robot_health__doc["`**RobotHealthTask**`"]@{ shape: text }
        robot_health__handle_robot_status["handle_robot_status"]
        robot_health__populate_audio_buffer["populate_audio_buffer"]
        robot_health__publish_audio_health["publish_audio_health (timer)"]
        robot_health__publish_video_health["publish_video_health (timer)"]
        robot_health__recieve_video["recieve_video"]
    end
    subgraph robot_message_splitter
        robot_message_splitter__doc["`**RobotMessageSplitterTask**`"]@{ shape: text }
        robot_message_splitter__split_message["split_message"]
    end
    subgraph scene_state
        scene_state__doc["`**SceneStateTask**`"]@{ shape: text }
        scene_state__on_track_identities["on_track_identities"]
        scene_state__process_robot_status["process_robot_status"]
        scene_state__process_scene_description["process_scene_description"]
    end
    subgraph text_to_speech
        text_to_speech__doc["`**TextToSpeechTask**`"]@{ shape: text }
        text_to_speech__create_speech["create_speech"]
    end
    subgraph transcription
        transcription__doc["`**TranscriptionTask**`"]@{ shape: text }
        transcription__keep_alive["keep_alive (timer)"]
        transcription__transcribe_audio_chunk["transcribe_audio_chunk"]
        transcription__update_character_id["update_character_id"]
    end
    subgraph verbal_response
        verbal_response__doc["`**VerbalResponseTask**`"]@{ shape: text }
        verbal_response__generate_verbal_response["generate_verbal_response"]
        verbal_response__handle_gate_acceptance["handle_gate_acceptance"]
        verbal_response__update_scene_state["update_scene_state"]
    end
    subgraph verbal_response_decider
        verbal_response_decider__doc["`**VerbalResponseDeciderBrain**`"]@{ shape: text }
        verbal_response_decider__handle_gate_feedback["handle_gate_feedback"]
        verbal_response_decider__on_character_change["on_character_change"]
        verbal_response_decider__process_transcript["process_transcript"]
        verbal_response_decider__record_accepted_output["record_accepted_output"]
    end
    subgraph visual_summary_generator
        visual_summary_generator__doc["`**VisualSummaryGenerator**`"]@{ shape: text }
        visual_summary_generator__process_transcript["process_transcript"]
    end
    subgraph voice_activity_detection
        voice_activity_detection__doc["`**VoiceActivityDetectionTask**`"]@{ shape: text }
        voice_activity_detection__detect_voice_activity["detect_voice_activity"]
    end
    detection_enrichment__enrich_detections -- enriched_scene_description --> gaze_engagement__process_scene_description
    detection_enrichment__enrich_detections -- enriched_scene_description --> image_detection_aligner__process_scene_description
    detection_enrichment__enrich_detections -- enriched_scene_description --> scene_state__process_scene_description
    gaze_engagement__process_scene_description -. gaze_engagement .-> verbal_response_decider__process_transcript
    image_detection_aligner__process_image -- aligned --> person_recognition__process_aligned_image
    image_detection_aligner__process_image -. latest_aligned .-> verbal_response__generate_verbal_response
    image_detection_aligner__process_scene_description -- aligned --> person_recognition__process_aligned_image
    image_detection_aligner__process_scene_description -. latest_aligned .-> verbal_response__generate_verbal_response
    motor_cortex__handle_action_request -- message_to_robot --> system_output__message_to_robot
    output_gate__drain_audio_and_actions -- accepted_output --> verbal_response__handle_gate_acceptance
    output_gate__drain_audio_and_actions -- audio_output --> system_output__audio_output
    output_gate__drain_audio_and_actions -- last_accepted_output --> verbal_response_decider__record_accepted_output
    output_gate__drain_audio_and_actions -- new_character_id --> transcription__update_character_id
    output_gate__drain_audio_and_actions -- new_character_id --> verbal_response_decider__on_character_change
    output_gate__drain_audio_and_actions -- requested_action --> motor_cortex__handle_action_request
    output_gate__drain_audio_and_actions -- response_decision_feedback --> verbal_response_decider__handle_gate_feedback
    person_recognition__process_aligned_image -- message_to_robot --> system_output__message_to_robot
    person_recognition__process_aligned_image -- track_identities --> scene_state__on_track_identities
    person_recognition__process_aligned_image -. latest_track_identities .-> verbal_response__generate_verbal_response
    robot_message_splitter__split_message -- robot_status --> robot_health__handle_robot_status
    robot_message_splitter__split_message -- robot_status --> scene_state__process_robot_status
    robot_message_splitter__split_message -- scene_description --> detection_enrichment__enrich_detections
    robot_message_splitter__split_message -- tool_invocation_response --> motor_cortex__process_tool_call_result
    scene_state__on_track_identities -- scene_state --> verbal_response__update_scene_state
    scene_state__process_robot_status -- scene_state --> verbal_response__update_scene_state
    scene_state__process_scene_description -- scene_state --> verbal_response__update_scene_state
    system_input__audio_input -- input_audio_chunk --> robot_health__populate_audio_buffer
    system_input__audio_input -- input_audio_chunk --> transcription__transcribe_audio_chunk
    system_input__audio_input -- input_audio_chunk --> voice_activity_detection__detect_voice_activity
    system_input__image_input -- image --> image_detection_aligner__process_image
    system_input__image_input -- image --> robot_health__recieve_video
    system_input__image_input -. latest_image .-> verbal_response__generate_verbal_response
    system_input__image_input -. latest_image .-> visual_summary_generator__process_transcript
    system_input__message_from_robot -- message_from_robot --> robot_message_splitter__split_message
    text_to_speech__create_speech -- audio_chunk --> output_gate__store_audio
    transcription -- verbal_input --> verbal_response__generate_verbal_response
    transcription -- verbal_input --> verbal_response_decider__process_transcript
    transcription -- verbal_input --> visual_summary_generator__process_transcript
    verbal_response__generate_verbal_response -- input_text_chunk --> text_to_speech__create_speech
    verbal_response__generate_verbal_response -- verbal_response_done --> output_gate__store_verbal_response_done
    verbal_response_decider__process_transcript -- response_decision --> output_gate__on_response_decision
```
