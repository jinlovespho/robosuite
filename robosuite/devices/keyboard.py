"""
Driver class for Keyboard controller.
"""

import numpy as np
from pynput.keyboard import Controller, Key, Listener

from robosuite.devices import Device
from robosuite.utils.transform_utils import rotation_matrix


class Keyboard(Device):
    """
    A minimalistic driver class for a Keyboard.
    Args:
        env (RobotEnv): The environment which contains the robot(s) to control
                        using this device.
        pos_sensitivity (float): Magnitude of input position command scaling
        rot_sensitivity (float): Magnitude of scale input rotation commands scaling
    """

    def __init__(self, env, pos_sensitivity=1.0, rot_sensitivity=1.0, bimanual=False):
        super().__init__(env)

        # If True, a second key cluster (w-a-s-d-c-v / t-g-f-u-i-k / Tab) drives the
        # "left" arm simultaneously with the usual keys driving the "right" arm,
        # instead of requiring 's' to toggle which single arm is active.
        self.bimanual = bimanual

        self._display_controls()

        self._reset_state = 0
        self._enabled = False
        self._pos_step = 0.05

        self.pos_sensitivity = pos_sensitivity
        self.rot_sensitivity = rot_sensitivity

        # make a thread to listen to keyboard and register our callback functions
        self.listener = Listener(on_press=self.on_press, on_release=self.on_release)

        # start listening
        self.listener.start()

    def _display_controls(self):
        """
        Method to pretty print controls.
        """

        def print_command(char, info):
            char += " " * (30 - len(char))
            print("{}\t{}".format(char, info))

        print("")
        print_command("Keys", "Command")
        print_command("q", "reset simulation")
        if self.bimanual:
            print_command("o", "toggle RIGHT gripper (open/close)")
            print_command("p-;-l-'", "move RIGHT hand horizontally in x-y plane")
            print_command(",-.", "move RIGHT hand vertically")
            print_command("u-i", "rotate RIGHT hand (yaw)")
            print_command("j-k", "rotate RIGHT hand (pitch)")
            print_command("n-m", "rotate RIGHT hand (roll)")
            print_command("e", "toggle LEFT gripper (open/close)")
            print_command("w-s-a-d", "move LEFT hand horizontally in x-y plane")
            print_command("c-x", "move LEFT hand vertically")
            print_command("r-t", "rotate LEFT hand (yaw)")
            print_command("f-g", "rotate LEFT hand (pitch)")
            print_command("b-v", "rotate LEFT hand (roll)")
            print_command("h", "toggle RIGHT-hand/base mode (if applicable)")
            print_command("=", "switch active robot (if multi-robot environment)")
        else:
            print_command("o", "toggle gripper (open/close)")
            print_command("p-;-l-'", "move horizontally in x-y plane")
            print_command(",-.", "move vertically")
            print_command("u-i", "rotate (yaw)")
            print_command("j-k", "rotate (pitch)")
            print_command("n-m", "rotate (roll)")
            print_command("h", "toggle arm/base mode (if applicable)")
            print_command("s", "switch active arm (if multi-armed robot)")
            print_command("=", "switch active robot (if multi-robot environment)")
        print("")

    def _reset_internal_state(self):
        """
        Resets internal state of controller, except for the reset signal.
        """
        super()._reset_internal_state()

        self.rotation = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
        self.raw_drotation = np.zeros(3)  # immediate roll, pitch, yaw delta values from keyboard hits
        self.last_drotation = np.zeros(3)
        self.pos = np.zeros(3)  # (x, y, z)
        self.last_pos = np.zeros(3)

        if self.bimanual:
            # independent accumulators for the left hand, driven simultaneously
            self.rotation_left = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
            self.raw_drotation_left = np.zeros(3)
            self.last_drotation_left = np.zeros(3)
            self.pos_left = np.zeros(3)
            self.last_pos_left = np.zeros(3)
            self.grasp_left = False

    def start_control(self):
        """
        Method that should be called externally before controller can
        start receiving commands.
        """
        self._reset_internal_state()
        self._reset_state = 0
        self._enabled = True

    def get_controller_state(self):
        """
        Grabs the current state of the keyboard.
        Returns:
            dict: A dictionary containing dpos, orn, unmodified orn, grasp, and reset
        """

        dpos = self.pos - self.last_pos
        self.last_pos = np.array(self.pos)
        raw_drotation = (
            self.raw_drotation - self.last_drotation
        )  # create local variable to return, then reset internal drotation
        self.last_drotation = np.array(self.raw_drotation)
        state = dict(
            dpos=dpos,
            rotation=self.rotation,
            raw_drotation=raw_drotation,
            grasp=int(self.grasp),
            reset=self._reset_state,
            base_mode=int(self.base_mode),
        )

        if self.bimanual:
            dpos_left = self.pos_left - self.last_pos_left
            self.last_pos_left = np.array(self.pos_left)
            raw_drotation_left = self.raw_drotation_left - self.last_drotation_left
            self.last_drotation_left = np.array(self.raw_drotation_left)
            state.update(
                dpos_left=dpos_left,
                rotation_left=self.rotation_left,
                raw_drotation_left=raw_drotation_left,
                grasp_left=int(self.grasp_left),
            )

        return state

    def on_press(self, key):
        """
        Key handler for key presses.
        Args:
            key (str): key that was pressed
        """

        try:
            # controls for moving position
            # p/; drive x, l/' drive y (swapped from the original p/;->y, l/'->x)
            if key.char == "p":
                self.pos[0] -= self._pos_step * self.pos_sensitivity  # dec x
            elif key.char == ";":
                self.pos[0] += self._pos_step * self.pos_sensitivity  # inc x
            elif key.char == "l":
                self.pos[1] -= self._pos_step * self.pos_sensitivity  # dec y
            elif key.char == "'":
                self.pos[1] += self._pos_step * self.pos_sensitivity  # inc y
            elif key.char == ",":
                self.pos[2] -= self._pos_step * self.pos_sensitivity  # dec z
            elif key.char == ".":
                self.pos[2] += self._pos_step * self.pos_sensitivity  # inc z

            # controls for moving orientation
            elif key.char == "n":
                drot = rotation_matrix(angle=0.1 * self.rot_sensitivity, direction=[1.0, 0.0, 0.0])[:3, :3]
                self.rotation = self.rotation.dot(drot)  # rotates x
                self.raw_drotation[1] -= 0.1 * self.rot_sensitivity
            elif key.char == "m":
                drot = rotation_matrix(angle=-0.1 * self.rot_sensitivity, direction=[1.0, 0.0, 0.0])[:3, :3]
                self.rotation = self.rotation.dot(drot)  # rotates x
                self.raw_drotation[1] += 0.1 * self.rot_sensitivity
            elif key.char == "j":
                drot = rotation_matrix(angle=0.1 * self.rot_sensitivity, direction=[0.0, 1.0, 0.0])[:3, :3]
                self.rotation = self.rotation.dot(drot)  # rotates y
                self.raw_drotation[0] += 0.1 * self.rot_sensitivity
            elif key.char == "k":
                drot = rotation_matrix(angle=-0.1 * self.rot_sensitivity, direction=[0.0, 1.0, 0.0])[:3, :3]
                self.rotation = self.rotation.dot(drot)  # rotates y
                self.raw_drotation[0] -= 0.1 * self.rot_sensitivity
            elif key.char == "i":
                drot = rotation_matrix(angle=0.1 * self.rot_sensitivity, direction=[0.0, 0.0, 1.0])[:3, :3]
                self.rotation = self.rotation.dot(drot)  # rotates z
                self.raw_drotation[2] += 0.1 * self.rot_sensitivity
            elif key.char == "u":
                drot = rotation_matrix(angle=-0.1 * self.rot_sensitivity, direction=[0.0, 0.0, 1.0])[:3, :3]
                self.rotation = self.rotation.dot(drot)  # rotates z
                self.raw_drotation[2] -= 0.1 * self.rot_sensitivity

            # controls for moving the LEFT hand (bimanual mode only), mirroring the
            # right-hand key layout above on a separate key cluster so both hands
            # can be driven simultaneously
            # w/s drive x, a/d drive y (swapped from the original w/s->y, a/d->x)
            elif self.bimanual and key.char == "w":
                self.pos_left[0] -= self._pos_step * self.pos_sensitivity  # dec x
            elif self.bimanual and key.char == "s":
                self.pos_left[0] += self._pos_step * self.pos_sensitivity  # inc x
            elif self.bimanual and key.char == "a":
                self.pos_left[1] -= self._pos_step * self.pos_sensitivity  # dec y
            elif self.bimanual and key.char == "d":
                self.pos_left[1] += self._pos_step * self.pos_sensitivity  # inc y
            elif self.bimanual and key.char == "c":
                self.pos_left[2] -= self._pos_step * self.pos_sensitivity  # dec z
            elif self.bimanual and key.char == "x":
                self.pos_left[2] += self._pos_step * self.pos_sensitivity  # inc z

            elif self.bimanual and key.char == "b":
                drot = rotation_matrix(angle=0.1 * self.rot_sensitivity, direction=[1.0, 0.0, 0.0])[:3, :3]
                self.rotation_left = self.rotation_left.dot(drot)  # rotates x
                self.raw_drotation_left[1] -= 0.1 * self.rot_sensitivity
            elif self.bimanual and key.char == "v":
                drot = rotation_matrix(angle=-0.1 * self.rot_sensitivity, direction=[1.0, 0.0, 0.0])[:3, :3]
                self.rotation_left = self.rotation_left.dot(drot)  # rotates x
                self.raw_drotation_left[1] += 0.1 * self.rot_sensitivity
            elif self.bimanual and key.char == "f":
                drot = rotation_matrix(angle=0.1 * self.rot_sensitivity, direction=[0.0, 1.0, 0.0])[:3, :3]
                self.rotation_left = self.rotation_left.dot(drot)  # rotates y
                self.raw_drotation_left[0] += 0.1 * self.rot_sensitivity
            elif self.bimanual and key.char == "g":
                drot = rotation_matrix(angle=-0.1 * self.rot_sensitivity, direction=[0.0, 1.0, 0.0])[:3, :3]
                self.rotation_left = self.rotation_left.dot(drot)  # rotates y
                self.raw_drotation_left[0] -= 0.1 * self.rot_sensitivity
            elif self.bimanual and key.char == "r":
                drot = rotation_matrix(angle=0.1 * self.rot_sensitivity, direction=[0.0, 0.0, 1.0])[:3, :3]
                self.rotation_left = self.rotation_left.dot(drot)  # rotates z
                self.raw_drotation_left[2] += 0.1 * self.rot_sensitivity
            elif self.bimanual and key.char == "t":
                drot = rotation_matrix(angle=-0.1 * self.rot_sensitivity, direction=[0.0, 0.0, 1.0])[:3, :3]
                self.rotation_left = self.rotation_left.dot(drot)  # rotates z
                self.raw_drotation_left[2] -= 0.1 * self.rot_sensitivity

        except AttributeError as e:
            pass

    def on_release(self, key):
        """
        Key handler for key releases.
        Args:
            key (str): key that was pressed
        """

        try:
            # controls for grasping (right hand / single active arm)
            # Note: bound to 'o' rather than spacebar -- MuJoCo's native "Simulate"
            # viewer reserves Space to pause/unpause the physics, so toggling the
            # gripper with it would also stall the sim.
            if key.char == "o":
                self.grasp_states[self.active_robot][self.active_arm_index] = not self.grasp_states[self.active_robot][
                    self.active_arm_index
                ]  # toggle gripper

            # controls for grasping the left hand (bimanual mode only)
            # Note: bound to 'e' rather than Tab -- MuJoCo's native "Simulate" viewer
            # reserves Tab/Shift-Tab to toggle its own UI side panels.
            elif key.char == "e":
                if self.bimanual:
                    self.grasp_left = not self.grasp_left

            # controls for mobile base (only applicable if mobile base present)
            elif key.char == "h":
                self.base_modes[self.active_robot] = not self.base_modes[self.active_robot]  # toggle mobile base

            # user-commanded reset
            elif key.char == "q":
                self._reset_state = 1
                self._enabled = False
                self._reset_internal_state()

            # switching the single "active" arm is only meaningful outside bimanual
            # mode, where both arms are already driven simultaneously
            elif not self.bimanual and key.char == "s":
                self.active_arm_index = (self.active_arm_index + 1) % len(self.all_robot_arms[self.active_robot])

            elif key.char == "=":
                self.active_robot = (self.active_robot + 1) % self.num_robots

        except AttributeError as e:
            pass

    def _postprocess_device_outputs(self, dpos, drotation):
        drotation = drotation * 1.5
        dpos = dpos * 75

        dpos = np.clip(dpos, -1, 1)
        drotation = np.clip(drotation, -1, 1)

        return dpos, drotation

    def input2action(self, mirror_actions=False, goal_update_mode="target"):
        """
        Same as Device.input2action, except that when self.bimanual is True it drives
        the "right" and "left" arms simultaneously from two independent key clusters,
        instead of gating all movement keys behind a single 's'-toggled active arm.
        """
        if not self.bimanual:
            return super().input2action(mirror_actions=mirror_actions, goal_update_mode=goal_update_mode)

        robot = self.env.robots[self.active_robot]
        arms = robot.arms
        assert "right" in arms and "left" in arms and len(arms) == 2, (
            "bimanual keyboard control (--enable_bimanual) requires a two-armed robot with "
            f"'right' and 'left' arms, got arms={arms}"
        )

        state = self.get_controller_state()
        if state["reset"]:
            return None

        dpos, raw_drotation, grasp = state["dpos"], state["raw_drotation"], state["grasp"]
        dpos_left, raw_drotation_left, grasp_left = (
            state["dpos_left"],
            state["raw_drotation_left"],
            state["grasp_left"],
        )

        if mirror_actions:
            dpos[0] *= -1
            dpos[1] *= -1
            raw_drotation[0] *= -1
            raw_drotation[1] *= -1
            dpos_left[0] *= -1
            dpos_left[1] *= -1
            raw_drotation_left[0] *= -1
            raw_drotation_left[1] *= -1

        drotation = raw_drotation[[1, 0, 2]]
        drotation[2] = -drotation[2]
        dpos, drotation = self._postprocess_device_outputs(dpos, drotation)

        drotation_left = raw_drotation_left[[1, 0, 2]]
        drotation_left[2] = -drotation_left[2]
        dpos_left, drotation_left = self._postprocess_device_outputs(dpos_left, drotation_left)

        grasp = 1 if grasp else -1
        grasp_left = 1 if grasp_left else -1

        base_mode = bool(state["base_mode"])
        if robot.is_mobile and base_mode:
            # while driving the base, the right-hand key cluster drives the base/torso
            # instead of the right arm (mirrors single-arm Device.input2action); the
            # left arm keeps moving independently
            right_norm_delta = np.zeros(6)
            base_ac = np.array([dpos[0], dpos[1], drotation[2]])
            device_torso_input = dpos[2]
        else:
            right_norm_delta = np.concatenate([dpos, drotation])
            base_ac = np.zeros(3)
            device_torso_input = 0.0

        left_norm_delta = np.concatenate([dpos_left, drotation_left])

        ac_dict = {}
        for arm, norm_delta, g in (("right", right_norm_delta, grasp), ("left", left_norm_delta, grasp_left)):
            controller = robot.part_controllers[arm]
            assert controller.name in [
                "OSC_POSE",
                "JOINT_POSITION",
            ], "only supporting OSC_POSE and JOINT_POSITION for now"

            arm_action = self.get_arm_action(robot, arm, norm_delta=norm_delta, goal_update_mode=goal_update_mode)
            ac_dict[f"{arm}_abs"] = arm_action["abs"]
            ac_dict[f"{arm}_delta"] = arm_action["delta"]

            gripper = robot.gripper[arm]
            if hasattr(gripper, "grasp_qpos"):
                ac_dict[f"{arm}_gripper"] = getattr(gripper, "grasp_qpos")[g]
            else:
                ac_dict[f"{arm}_gripper"] = np.array([g] * gripper.dof)

        if robot.is_mobile:
            ac_dict["base"] = base_ac
            ac_dict["base_mode"] = np.array([1 if base_mode else -1])

        if hasattr(robot, "torso") and robot.torso is not None:
            # only support single joint torso for now
            if self.env.robots[0].composite_controller.part_controllers["torso"].joint_dim == 1:
                ac_dict["torso"] = self.get_torso_action(robot, device_torso_input)

        # clip actions between -1 and 1
        for (k, v) in ac_dict.items():
            if "abs" not in k and "gripper" not in k:
                ac_dict[k] = np.clip(v, -1, 1)

        return ac_dict
