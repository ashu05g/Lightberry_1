# Cloud Orchestration

This document proposes a cloud architecture where the orchestrator is a standalone service which manages a pool of session hosts.

## Terminology

- **Deployment**: A full deployment of our software stack including orchestration, _Sessions_, any on-prem inference, etc.
  Right now we only have one deployment of our cloud software, but we may have customers who need isolated hosting or hosting in mainland China and cannot use our primary deployment.
- **Session Orchestrator**: The server robots connect to in order to request a _Session_.
- **Session Hosts**: A session host is the worker responsible for hosting _Sessions_. More than 1 _Session_ can live on a _Session Host_.
- **Session**: A live connection between a robot and a cloud server allowing the robot to be socially intelligent.

## Design constraints

- Assuming between 0 and 1,000 active robots.
- Cloud-neutral as possible so we can host in AWS, GCP, or Alibaba.

## Background

Currently the _Orchestrator_ runs each session as threads inside its own process. This is problematic for several reasons:

- The garbage collector pauses (which grow based on session count) are shared across all threads.
- The default Python build has a global interpreter lock. Free-threaded Python has a different ABI that is not widely supported. So threading doesn't scale well right now.
- This system is designed to run multiple orchestrators per region. There is not currently a programmatic way to find out which orchestrator a robot is attached (to debug it from the UI for example).

## Proposed Architecture

We should have a single _Orchestrator_ per _Deployment_.
The _Orchestrator_ manage many _Session Hosts_ across regions.

```mermaid
%%{init: {'theme': 'neo'}}%%
flowchart LR
    subgraph MainRegion[☁️ us-west-1]
        Orchestrator[🖥️ Orchestrator]
    end

    subgraph EdgeRegion1[☁️ edge-region-1]
        subgraph SessionHost11[🖥️ Session Host 1]
            Session1["Session 1"]
            SessionN["Session N"]
        end
        Orchestrator--HTTP-->SessionHost11
        Orchestrator--HTTP-->SessionHost1N[🖥️ Session Host N]
    end

    subgraph EdgeRegionN[☁️ edge-region-n]
        Orchestrator--HTTP-->SessionHostN1[🖥️ Session Host 1]
        Orchestrator--HTTP-->SessionHostNN[🖥️ Session Host N]
    end
```

When a robot requests a session it makes an HTTP request with a JSON payload to the _Orchestrator_, which then picks an available _Session Host_ geographically near the robot, uses an HTTP request to spawn a session on that _Session Host_, then responds to the robot with connection credentials.

```mermaid
%%{init: {'theme': 'neo'}}%%
flowchart LR
    subgraph MainRegion[☁️ us-west-1]
        Orchestrator[🖥️ Orchestrator]
    end

    subgraph EdgeRegion1[☁️ edge-region-1]
        subgraph SessionHost11[🖥️ Session Host 1]
        end
    end

    Robot--CreateSessionRequest-->Orchestrator
    Orchestrator--Assign Session-->SessionHost11
    Orchestrator--CreateSessionResponse-->Robot
```

### Orchestrator

The _Orchestrator_'s function is to:

- Use the cloud host's APIs to discover, provision, and destroy VM instances based on load.
- Keep track of which sessions are assigned to which instances to allow the dashboard to connect to them for debugging.
- Create and assign sessions when a robot makes a request with a valid API key.

**Endpoints**

- `GET /health`: Healthcheck.
- `POST /create_session`: Create a new SRT session.
- `POST /webrtc/offer`: Create a WebRTC session.

#### `/create_session` Endpoint

This endpoint assigns a session ID, selects a _Session Host_, communicates with that host to create a session, then responds to the robot.

**Request Format**
Accepts a `lightberry.v1.CreateSessionRequest` (defined in Protobuf) which has been serialized to JSON.

**Response Format on Success**
Responds with a `lightberry.v1.CreateSessionResponse` (defined in Protobuf) serialized to JSON.

**Response Format on Error**

```json
{
  "$schema": "https://json-schema.org/draft-07/schema",
  "type": "object",
  "properties": {
    "error": {
      "type": "string",
      "description": ""
    }
  },
  "required": ["error"]
}
```

### Session Host

The session host service is a very small process management server.
Its only job is to manage processes and report how many of them it is running when polled by the _Orchestrator_.

When the session host spawns a session is creates a subprocess which runs the Python-based brains server and communicates with the robot over UDP.

**Endpoints**

- `GET /health`: Healthcheck.
- `GET /list`: List running session processes.
- `POST /create`: Create a new session process.

#### `/create` Endpoint

**Request Format**

```json
{
  "$schema": "https://json-schema.org/draft-07/schema",
  "type": "object",
  "properties": {
    "session_id": {
      "type": "string",
      "description": "The ID of the session to create"
    },
    "version": {
      "type": "string",
      "description": "The version of the software to use. If unset then the latest release is used."
    },
    "protocol": {
      "type": "string",
      "enum": ["webrtc", "srt"],
      "description": "The protocol to use for the session."
    },
    "create_session_request": {
      "type": "object",
      "description": "A `CreateSessionRequest`"
    }
  },
  "required": ["session_id", "create_session_request"]
}
```

**Response Format on Success (HTTP 200)**

```json
{
  "$schema": "https://json-schema.org/draft-07/schema",
  "type": "object",
  "properties": {
    "create_session_response": {
      "type": "object",
      "description": "A `CreateSessionResponse`"
    },
    "sdp": {
      "type": "string",
      "description": "The SDP response for WebRTC sessions"
    }
  },
  "required": ["create_session_response"]
}
```

**Response Format on Error**

```json
{
  "$schema": "https://json-schema.org/draft-07/schema",
  "type": "object",
  "properties": {
    "error": {
      "type": "string",
      "description": ""
    }
  },
  "required": ["error"]
}
```

## Alternatives

### [Kubernetes](https://kubernetes.io/)

We could replace the custom session host and some of the session management code of the _Orchestrator_ by using Kubernetes for workload orchestration.

**Pros**:

- Well known
- Managed offerings
- Highly flexible

**Cons**:

- Need cluster per region and Kuberentes requires dedicated control plane nodes (can use K3s to reduce this burden). Usually 2 or 3 nodes is the minimum.
- Deploying without managed offerings (EKS, GKE, AKS) is complex
- Complicated, heavy weight, hard to monitor
  - You send a Pod and it can get delayed, stuck, or rescheduled for a variety of complex reasons
- Requires Docker
- The virtual network can be complicated

### [Nomad](https://developer.hashicorp.com/nomad)

**Pros**:

- Lighter and easier to deploy than Kubernetes

**Cons**:

- Not well known

## Future

In the future the cloud orchestration system may also handle orchestrating inference servers.
If we choose to runs models internally on there will be an M:N mapping from sessions to inference hosts that will need to be maintained intelligently to avoid high costs or high latency.
