import abc
import json
import logging
import subprocess

_LOGGER = logging.getLogger(__name__)


def get_ipv6_addresses() -> list[str]:
    """Get global IPv6 addresses using the ip command.

    Returns:
        List of global-scope IPv6 addresses.
    """
    ipv6_addresses: list[str] = []

    try:
        output = subprocess.check_output(["ip", "-6", "--json", "addr", "show", "scope", "global"], text=True)
        interfaces = json.loads(output)

        for interface in interfaces:
            addr_info = interface.get("addr_info", [])
            for addr in addr_info:
                local_addr = addr.get("local")
                if local_addr:
                    ipv6_addresses.append(local_addr)

    except subprocess.CalledProcessError as error:
        _LOGGER.warning("Failed to get IPv6 addresses: %s", error)
    except json.JSONDecodeError as error:
        _LOGGER.warning("Failed to parse ip command output: %s", error)
    except FileNotFoundError:
        _LOGGER.warning("ip command not found")

    return ipv6_addresses


class SecretAccesor(abc.ABC):
    """Secret accessor interface."""

    @classmethod
    @abc.abstractmethod
    async def get_secret(cls, secret_name: str, environment_variable: str) -> str:
        """Retrieve the value of a secret.

        Args:
            secret_name: Name of the secret to retrieve.
            environment_variable: Environment variable name to use to override the secret value.

        Returns:
            The secret value as a string if it exists.
        """
