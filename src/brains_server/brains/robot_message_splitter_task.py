from brains_server.task_system.task import Publisher, Subscribe, Task, dont_instrument
from lightberry.v1 import cloud_interface_pb2, robot_status_pb2, scene_description_pb2


class RobotMessageSplitterTask(Task):
    """Split `RobotToCloudData` oneof messages into typed channels."""

    @dont_instrument
    async def split_message(
        self,
        message_from_robot: Subscribe[cloud_interface_pb2.RobotToCloudData],
        robot_status: Publisher[robot_status_pb2.RobotStatus],
        scene_description: Publisher[scene_description_pb2.SceneDescription],
        tool_invocation_response: Publisher[cloud_interface_pb2.ToolInvocationResponse],
    ) -> None:
        """Publish one typed output based on the `event` oneof payload.

        Make sure to keep this in sync with the `RobotToCloudData` oneof payloads in `lightberry.v1.cloud_interface_pb2`.
        """
        match message_from_robot.WhichOneof("event"):
            case "robot_status":
                await robot_status.publish(message_from_robot.robot_status)
            case "scene_description":
                await scene_description.publish(message_from_robot.scene_description)
            case "tool_invocation_response":
                await tool_invocation_response.publish(message_from_robot.tool_invocation_response)
            case "audio_data":
                raise ValueError("audio_data is not supported - something upstream in the SRT server code is broken")
            case _:
                self.logger.error("Received RobotToCloudData without a supported event payload")
