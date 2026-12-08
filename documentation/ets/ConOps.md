# Concept of Operations (ConOps): Embedded Test Server (ETS)

---

> "Software speed now hinges on early alignment of silicon and system
> architecture. OEMs are not just deciding what to build, but how to build
> it." [1]

The Embedded Test Server (ETS) aligns control-system design with target silicon
from initial algorithm development through hardware qualification, executing the
same `#![no_std]` test, benchmark, and telemetry workflows across host unit
tests, pre-silicon instruction-set emulation, and physical microcontrollers.

---

## 1. System Topology

```mermaid
flowchart LR
    subgraph HOST ["Host Environment (Workstation or CI Runner)"]
        CONSOLE["Interactive Terminal"]
        RUNNER["Headless Runner"]
    end

    subgraph TARGET ["Target System (Silicon or QEMU)"]
        ETS[["Embedded Test Server (ETS)"]]
        UT["Unit Tests"]
        LOOP["Control Loop"]
        GAINS["Live Parameters"]
        ETS --- UT
        ETS --- LOOP
        ETS --- GAINS
    end

    subgraph PLANT ["Physical Plant / Hardware Interface"]
        HW["Sensors · Actuators · Power Electronics"]
    end

    HOST <-->|" Commands, Settings & Stream Data "| ETS
    ETS <==>|" Actuation & Sensor Ingestion "| PLANT
```

---

## 2. Stakeholders

| Stakeholder                            | Role & Operational Need                                                                                                                       |
|:---------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------|
| **Control Systems Engineer**           | Verifies numerical realization, benchmarks execution timing on target silicon, streams plant telemetry, and tunes controller parameters live. |
| **Embedded Firmware Engineer**         | Integrates `#![no_std]` test suites across target architectures, isolates hardware faults, and validates stack and Flash memory envelopes.    |
| **Automated CI / Verification Runner** | Executes headless target test suites under instruction-set emulation (QEMU) and on attached hardware rigs with deterministic verdicts.        |

---

## 3. Operational Scenarios

| #     | Scenario                 | Configuration                                        | Interface Boundary                                    | Operational Objective                            |
|:------|:-------------------------|:-----------------------------------------------------|:------------------------------------------------------|:-------------------------------------------------|
| **1** | **Unit Test**            | Host Native                                          | Test selection → Pass/fail verdict                    | Verify mathematical algorithms and realization   |
| **2** | **Emulator**             | Host + QEMU                                          | Emulated serial commands → Summary telemetry          | Pre-silicon execution on target ISA targets      |
| **3** | **Device Under Test**    | Physical Silicon (USB CDC / UART)                    | Benchmark command → Cycle count, duration, stack peak | Verify execution bounds on target hardware       |
| **4** | **Hardware in the Loop** | Modified DUT (Plant Sim) or Unmodified DUT (ETS Rig) | State injection ↔ Actuator commands & step telemetry  | Validate closed-loop timing and safe state fault |
| **5** | **Data Acquisition**     | Silicon with Plant Peripherals                       | Stimulus pattern → High-rate telemetry stream         | Stream high-rate state for model identification  |
| **6** | **Live Tuning**          | Interactive Session                                  | Parameter mutation command ↔ Verification telemetry   | Update controller gains during live execution    |

### 3.1 Algorithm & Unit Test Execution

```mermaid
flowchart LR
    HOST["Host Environment<br/>(Automated Runner)"]

    subgraph TARGET ["Target System"]
        ETS[["Embedded Test Server<br/>Dispatch & Exception Isolation"]]
        ALG["Algorithms Under Test<br/>Stimulus → Output Assertion"]
    end

    HOST -->|" 1. Select & Dispatch Test "| ETS
    ETS -->|" 2. Execute Case "| ALG
    ETS -->|" 3. Verdict & Failure Record "| HOST
```

*Figure 3.1: Algorithm & Unit Test Execution - Host-native algorithmic
verification during initial-stage control design and continuous integration.*

### 3.2 Target Emulation (QEMU)

```mermaid
flowchart LR
    subgraph SERVER ["Host Execution (CI / Development Container)"]
        RUNNER["Headless Runner<br/>1. Spawns QEMU · 4. Collects Artifacts"]

        subgraph SIM ["Virtual Machine"]
            VCHIP[["Firmware Image + ETS<br/>2. Emulates Core & Peripherals<br/>3. Runs Suites & Terminates"]]
        end

        RUNNER <-->|" Emulated Serial Link "| VCHIP
        VCHIP -.->|" Execution Results & Exit Code "| RUNNER
    end
```

*Figure 3.2: Target Emulation (QEMU) - Pre-silicon cross-architecture validation
in automated build and regression pipelines.*

### 3.3 Hardware Benchmarking (Silicon DUT)

```mermaid
flowchart LR
    HOST["Host Session<br/>Architecture & Clock Profiling"]

    subgraph MCU ["Physical Microcontroller (Device Under Test)"]
        S1["1. Bracket Entry<br/>Mask Interrupts & Paint Stack"]
        S2[["2. Test Execution<br/>Run on Target Silicon Core"]]
        S3["3. Bracket Exit<br/>Sample Cycles, SysTick & Peak Stack"]
        S1 --> S2 --> S3
    end

    HOST -->|" Dispatch Benchmark "| S1
    S3 -->|" Metrics Telemetry Frame "| HOST
```

*Figure 3.3: Hardware Benchmarking - Empirical timing closure and stack budget
validation on physical microcontroller silicon.*

### 3.4 Hardware-in-the-Loop Simulation (Closed-Loop Control)

Closed-loop verification separates into two distinct configurations depending on
whether the device under test (DUT) integrates ETS or runs unmodified production
firmware:

#### 3.4.1 Modified DUT (Internal Plant Simulation)

```mermaid
flowchart LR
    HOST["Host Environment<br/>(Plant Simulation & Step Orchestrator)"]

    subgraph MCU ["Target (Modified DUT)"]
        ETS[["Embedded Test Server (ETS)<br/>State Injection & Telemetry Streaming"]]
        CTRL["Discrete Controller<br/>Step Computation & Timing Guard"]
    end

    HOST -->|" 1. Step Command & Plant State "| ETS
    ETS -->|" 2. State Input "| CTRL
    CTRL -->|" 3. Actuator Output "| ETS
    ETS -->|" 4. Control Response "| HOST
```

*Figure 3.4.1: Modified DUT Simulation - Benchtop closed-loop control and
transient verification via target-injected plant dynamics.*

#### 3.4.2 Unmodified DUT (External ETS Rig)

```mermaid
flowchart LR
    HOST["Host Environment<br/>(Test Orchestration & Telemetry Capture)"]

    subgraph RIG ["Test Rig (ETS Harness)"]
        ETS[["Signal Generation & Sensor Sampling Core"]]
    end

    subgraph DUT ["Device Under Test (Unmodified Target)"]
        CTRL["Production Firmware<br/>(Closed-Loop Controller Execution)"]
    end

    HOST -->|" 1. Command "| RIG
    ETS ==>|" 2. Stimulus & Sensor Emulation "| CTRL
    CTRL ==>|" 3. Physical Actuation & Control Signals "| ETS
    RIG -->|" 4. Telemetry Frame "| HOST
```

*Figure 3.4.2: Unmodified DUT Rig - Flight-representative qualification testing
of release binaries against electrical interface hardware.*

### 3.5 Telemetry & Data Acquisition

```mermaid
flowchart LR
    PLANT["Physical Sensors & Plant<br/>Current, Velocity, Position"]

    subgraph MCU ["Target + ETS"]
        DAQ[["Data Acquisition Runtime"]]
    end

    HOST["Dataset Recording & Analysis"]
    PLANT -->|" Sensor Ingestion "| DAQ
    MCU -->|" Telemetry "| HOST
```

*Figure 3.5: Telemetry & Data Acquisition - Real-time sensor stream ingestion
for system identification and physical plant characterization.*

### 3.6 Live Parameter Tuning

```mermaid
flowchart LR
    HOST["Host client<br/>Live Gain Mutation"]

    subgraph MCU ["Running Controller Target"]
        V["1. Validate Bounds<br/>Verify Type & Limit Invariants"]
        U[["2. Atomically Apply<br/>Update Parameter Slot"]]
        C["3. Control Execution<br/>Subsequent Cycles Consume Gain"]
        V --> U --> C
    end

    HOST -->|" Set Parameter Request "| V
    C -->|" Telemetry Response "| HOST
```

*Figure 3.6: Live Parameter Tuning - In-situ controller calibration and gain
adjustment during active vehicle field commissioning.*

---

## References

[1] Synopsys, Inc., "Navigating Software-Defined Vehicle Development:
Accelerate Automotive Innovation with Silicon to System Design Solutions,"
Synopsys, Inc., 2025. [Online]. Available:
https://www.synopsys.com/resources/navigating-software-defined-vehicle-development/thank-you.html.
Accessed: Nov. 26, 2026.


