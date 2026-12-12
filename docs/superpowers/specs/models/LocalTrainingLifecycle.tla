----------------------- MODULE LocalTrainingLifecycle -----------------------
EXTENDS Naturals, FiniteSets
CONSTANTS Jobs, NoJob
ASSUME NoJob \notin Jobs
VARIABLES phase, lease, pending, running, launches, cancelling, archived, passed, serving, active
vars == <<phase, lease, pending, running, launches, cancelling, archived, passed, serving, active>>
Held == {"admitted", "preparing", "submitted", "unknown", "running", "verifying"}
Terminal == {"failed", "cancelled", "completed", "evaluating", "ready", "rejected"}
Init == /\ phase = [j \in Jobs |-> "queued"]
        /\ lease = NoJob /\ pending = {} /\ running = NoJob
        /\ launches = [j \in Jobs |-> 0] /\ cancelling = {}
        /\ archived = {} /\ passed = {} /\ serving = {} /\ active = NoJob

Admit(j) == /\ phase[j] = "queued" /\ lease = NoJob /\ j \notin cancelling
            /\ phase' = [phase EXCEPT ![j] = "admitted"] /\ lease' = j
            /\ UNCHANGED <<pending,running,launches,cancelling,archived,passed,serving,active>>
Prepare(j) == /\ phase[j] = "admitted" /\ j \notin cancelling
              /\ phase' = [phase EXCEPT ![j] = "preparing"]
              /\ UNCHANGED <<lease,pending,running,launches,cancelling,archived,passed,serving,active>>
Submit(j) == /\ phase[j] = "preparing" /\ j \notin cancelling /\ launches[j] = 0
             /\ phase' = [phase EXCEPT ![j] = "submitted"] /\ pending' = pending \cup {j}
             /\ UNCHANGED <<lease,running,launches,cancelling,archived,passed,serving,active>>
LoseAcknowledgement(j) == /\ phase[j] = "submitted"
                          /\ phase' = [phase EXCEPT ![j] = "unknown"]
                          /\ UNCHANGED <<lease,pending,running,launches,cancelling,archived,passed,serving,active>>
Launch(j) == /\ j \in pending /\ lease = j /\ running = NoJob /\ launches[j] = 0
             /\ running' = j /\ pending' = pending \ {j} /\ launches' = [launches EXCEPT ![j] = @ + 1]
             /\ UNCHANGED <<phase,lease,cancelling,archived,passed,serving,active>>
ObserveRunning(j) == /\ phase[j] \in {"submitted", "unknown"} /\ running = j
                     /\ phase' = [phase EXCEPT ![j] = "running"]
                     /\ UNCHANGED <<lease,pending,running,launches,cancelling,archived,passed,serving,active>>
ConfirmNoLaunch(j) == /\ j \in pending /\ running = NoJob
                      /\ phase' = [phase EXCEPT ![j] = IF j \in cancelling THEN "cancelled" ELSE "failed"]
                      /\ lease' = NoJob /\ pending' = pending \ {j}
                      /\ UNCHANGED <<running,launches,cancelling,archived,passed,serving,active>>
RequestCancel(j) == /\ phase[j] \in Held \cup {"queued"} /\ j \notin cancelling
                    /\ cancelling' = cancelling \cup {j}
                    /\ UNCHANGED <<phase,lease,pending,running,launches,archived,passed,serving,active>>
ExitSuccess(j) == /\ running = j /\ j \notin cancelling
                  /\ running' = NoJob /\ phase' = [phase EXCEPT ![j] = "verifying"]
                  /\ UNCHANGED <<lease,pending,launches,cancelling,archived,passed,serving,active>>
ExitFailure(j) == /\ running = j
                  /\ running' = NoJob /\ lease' = NoJob
                  /\ phase' = [phase EXCEPT ![j] = IF j \in cancelling THEN "cancelled" ELSE "failed"]
                  /\ UNCHANGED <<pending,launches,cancelling,archived,passed,serving,active>>
CancelIdle(j) == /\ phase[j] \in Held \cup {"queued"} /\ j \in cancelling
                 /\ running # j /\ j \notin pending
                 /\ phase' = [phase EXCEPT ![j] = "cancelled"]
                 /\ lease' = IF lease = j THEN NoJob ELSE lease
                 /\ UNCHANGED <<pending,running,launches,cancelling,archived,passed,serving,active>>
FailIdle(j) == /\ phase[j] \in {"admitted", "preparing", "verifying"}
               /\ running # j /\ j \notin pending
               /\ phase' = [phase EXCEPT ![j] = "failed"] /\ lease' = NoJob
               /\ UNCHANGED <<pending,running,launches,cancelling,archived,passed,serving,active>>
Publish(j) == /\ phase[j] = "verifying" /\ j \notin cancelling /\ running = NoJob
              /\ phase' = [phase EXCEPT ![j] = "completed"] /\ archived' = archived \cup {j} /\ lease' = NoJob
              /\ UNCHANGED <<pending,running,launches,cancelling,passed,serving,active>>
Evaluate(j) == /\ phase[j] = "completed" /\ j \in archived
               /\ phase' = [phase EXCEPT ![j] = "evaluating"]
               /\ UNCHANGED <<lease,pending,running,launches,cancelling,archived,passed,serving,active>>
Pass(j) == /\ phase[j] = "evaluating" /\ j \notin passed /\ passed' = passed \cup {j}
           /\ UNCHANGED <<phase,lease,pending,running,launches,cancelling,archived,serving,active>>
Reject(j) == /\ phase[j] = "evaluating" /\ phase' = [phase EXCEPT ![j] = "rejected"]
             /\ UNCHANGED <<lease,pending,running,launches,cancelling,archived,passed,serving,active>>
Ready(j) == /\ phase[j] = "evaluating" /\ j \in passed /\ j \in archived
            /\ phase' = [phase EXCEPT ![j] = "ready"] /\ serving' = serving \cup {j}
            /\ UNCHANGED <<lease,pending,running,launches,cancelling,archived,passed,active>>
Activate(j) == /\ phase[j] = "ready" /\ j \in serving /\ j \in archived /\ j \in passed
               /\ active' = j /\ UNCHANGED <<phase,lease,pending,running,launches,cancelling,archived,passed,serving>>
Next == \E j \in Jobs : Admit(j) \/ Prepare(j) \/ Submit(j) \/ LoseAcknowledgement(j) \/ Launch(j)
        \/ ObserveRunning(j) \/ ConfirmNoLaunch(j) \/ RequestCancel(j) \/ ExitSuccess(j)
        \/ ExitFailure(j) \/ CancelIdle(j) \/ FailIdle(j) \/ Publish(j) \/ Evaluate(j) \/ Pass(j)
        \/ Reject(j) \/ Ready(j) \/ Activate(j)
        \/ UNCHANGED vars
Spec == Init /\ [][Next]_vars
TypeOK == /\ phase \in [Jobs -> Held \cup Terminal \cup {"queued"}]
          /\ lease \in Jobs \cup {NoJob} /\ running \in Jobs \cup {NoJob}
          /\ launches \in [Jobs -> 0..1]
          /\ pending \subseteq Jobs /\ cancelling \subseteq Jobs /\ archived \subseteq Jobs
          /\ passed \subseteq Jobs /\ serving \subseteq Jobs /\ active \in Jobs \cup {NoJob}
ExclusiveLease == /\ {j \in Jobs : phase[j] \in Held} = (IF lease = NoJob THEN {} ELSE {lease})
                  /\ running = NoJob \/ running = lease
                  /\ pending \subseteq (IF lease = NoJob THEN {} ELSE {lease})
NoDuplicateLaunch == \A j \in Jobs : launches[j] <= 1 /\ (j \in pending => launches[j] = 0)
TerminalRelease == \A j \in Jobs : phase[j] \in Terminal => (lease # j /\ running # j /\ j \notin pending)
VerifiedPromotion == /\ serving \subseteq (archived \cap passed)
                     /\ active = NoJob \/ (active \in serving /\ phase[active] = "ready")
=============================================================================
