function h = helper_functions()

h.reference = @referenceCompletesLap;
h.reset = @pandaReset;
h.step = @pandaStep;
h.draw = @drawPandaScene;

% Collision interfaces
h.checkCollision = @armCollision;
h.checkSelfCollision = @armSelfCollision;
h.checkTableCollision = @armTableCollision;

% Table construction
h.createTable = @createTableGeometry;

end

function [obs,s] = sampleCandidate(c,stream)

    % Sample a joint configuration. Accept it when the hand lies
    % inside the workspace and the arm passes the collision check.
    foundStart = false;

    for attempt = 1:2000
        q = c.qMin + rand(stream,7,1).*(c.qMax - c.qMin);
        p = handPosition(c,q);

        if all(p >= c.box(:,1) & p <= c.box(:,2)) && ...
                ~armCollision(c,q)
            foundStart = true;
            break
        end
    end

    assert(foundStart, ...
        'Could not sample a valid starting pose in 2000 attempts.')

    s.q = q;
    s.p = p;

    % Sample the radius independently of the starting pose.
    s.radius = c.radiusRange(1) + diff(c.radiusRange)*rand(stream);

    % Leave one radius of clearance from each X and Y boundary.
    % The circle is horizontal, so its height can span the full Z range.
    margin = [s.radius; s.radius; 0];
    centerMin = c.box(:,1) + margin;
    centerMax = c.box(:,2) - margin;
    assert(all(centerMin <= centerMax),'Circle too large for workspace.')

    s.center = centerMin + rand(stream,3,1).*(centerMax - centerMin);

    offset = s.p - s.center;
    radialError = hypot(offset(1),offset(2)) - s.radius;
    s.pathError = hypot(radialError,offset(3));
    s.phase = atan2(offset(2),offset(1));

    s.tracking = s.pathError <= c.posTol;
    s.progress = 0;
    s.maxPathError = 0;

    if s.tracking
        s.maxPathError = s.pathError;
    end

    s.qdot = zeros(7,1);
    s.handVelocity = zeros(3,1);
    s.lastAction = zeros(7,1);
    s.stepCount = 0;
    s.reason = "running";
    s.rewardTerms = zeros(7,1);

    obs = pandaObservation(s);
end
%step function
function [obs,reward,isDone,s] = pandaStep(action,s,c)
    validateattributes(action,{'numeric'}, ...
        {'real','finite','size',[7 1]});

    a = min(max(action,-c.maxIncrement),c.maxIncrement);
    qNext = s.q + a;
    s.stepCount = s.stepCount + 1;
    s.requestedAction = action;
    s.clippedAction = a;
    s.proposedQ = qNext;

    % Reject invalid motion. The terminal observation describes the
    % last accepted pose. The attempted command stays in Info.
    if any(qNext < c.qMin | qNext > c.qMax)

        s.reason = "joint limit";

    elseif armSelfCollision(c,qNext)

        s.reason = "self collision";

    elseif armTableCollision(c,qNext)

        s.reason = "table collision";

    end

    if s.reason ~= "running"
        s.rewardTerms = [zeros(6,1); -c.failurePenalty];
        reward = sum(s.rewardTerms);
        isDone = true;
        obs = pandaObservation(s);
        return
    end

    pNext = handPosition(c,qNext);
    offset = pNext - s.center;
    radialError = hypot(offset(1),offset(2)) - s.radius;
    heightError = offset(3);
    pathError = hypot(radialError,heightError);

    phase = atan2(offset(2),offset(1));
    rawChange = phase - s.phase;
    signedChange = c.direction * atan2(sin(rawChange),cos(rawChange));

    wasTracking = s.tracking;
    s.pathError = pathError;
    s.tracking = pathError <= c.posTol;
    progressReward = 0;

    % Count angular motion only when both ends of the step are in tolerance.
    if wasTracking && s.tracking
        s.progress = s.progress + signedChange;
        s.maxPathError = max(s.maxPathError,pathError);
        progressReward = min(max(signedChange,0),c.progressCap);
    end
    smoothPenalty = sum((a - s.lastAction).^2);
    lowerGap = max(0,c.qMin + c.jointMargin - qNext);
    upperGap = max(0,qNext - (c.qMax - c.jointMargin));
    jointPenalty = sum(lowerGap.^2 + upperGap.^2);

    J = geometricJacobian(c.robot,[qNext.' c.fingers],c.eeName);
    sigmaMin = min(svd(J(4:6,1:7)));
    s.sigmaMin = sigmaMin;
    singularityPenalty = max(0,c.sigmaSafe - sigmaMin)^2;

    rawTerms = [-radialError^2; -heightError^2; progressReward; ...
                -smoothPenalty; -jointPenalty; -singularityPenalty];
    s.rewardTerms = [c.weights(:).*rawTerms; 0];
    baseReward = sum(s.rewardTerms);

    s.qdot = (qNext - s.q)/c.dt;
    s.handVelocity = (pNext - s.p)/c.dt;
    s.q = qNext;
    s.p = pNext;
    s.phase = phase;
    s.lastAction = a;

    if wasTracking && baseReward < c.rewardThreshold
        s.reason = "reward threshold";
        s.rewardTerms(7) = -c.failurePenalty;
    elseif s.tracking && s.progress >= 2*pi
        s.reason = "success";
    elseif s.stepCount >= c.maxSteps
        s.reason = "timeout";
    end

    obs = pandaObservation(s);
    reward = sum(s.rewardTerms);
    isDone = s.reason ~= "running";
end

%observing function
function obs = pandaObservation(s)
    obs = [s.q;                 %  1:7
           s.qdot;              %  8:14
           s.p - s.center;      % 15:17
           s.handVelocity;      % 18:20
           s.radius;            % 21
           s.lastAction];       % 22:28
end

function p = handPosition(c,q)
    T = getTransform(c.robot,[q.' c.fingers],c.eeName);
    p = T(1:3,4);
end


function hit = armSelfCollision(c,q)
% Self-collision between Panda robot bodies.
% Uses the same exclusions as the original implementation.

skip = pandaSkippedPairs(c);

qFull = [q(:).' c.fingers];

hit = checkCollision( ...
    c.robot, ...
    qFull, ...
    'SkippedSelfCollisions',skip);

end


function hit = armTableCollision(c,q)
% Check all Panda bodies against the tabletop.
% The robot base (panda_link0) is deliberately excluded
% from the table-contact test because it is mounted on it.

qFull = [q(:).' c.fingers];

skip = pandaSkippedPairs(c);

[~,separationDist] = checkCollision( ...
    c.robot, ...
    qFull, ...
    c.tableCollision, ...
    'SkippedSelfCollisions',skip, ...
    'Exhaustive','on');

% Robot body rows: 1 to NumBodies.
% Base row: NumBodies + 1 (deliberately excluded).
bodyRows = 1:c.robot.NumBodies;

% World-object columns start after the robot body
% and base columns.
tableColumns = ...
    (c.robot.NumBodies + 2): ...
    (c.robot.NumBodies + 1 + numel(c.tableCollision));

worldDistances = ...
    separationDist(bodyRows,tableColumns);

% NaN indicates an actual collision.
hit = any(isnan(worldDistances(:)));

end


function hit = armCollision(c,q)
% Combined collision check used by reset validation.

hit = armSelfCollision(c,q) || ...
    armTableCollision(c,q);

end


function skip = pandaSkippedPairs(c)
% Preserve the original Panda collision exclusions.

bodies = c.robot.Bodies;

skip = cell(numel(bodies)+1,2);

for k = 1:numel(bodies)

    skip(k,:) = { ...
        bodies{k}.Parent.Name, ...
        bodies{k}.Name};

end

% The hand and link 7 are connected through fixed joints.
skip(end,:) = {'panda_link7','panda_hand'};

end


function [table,tableCollision] = createTableGeometry()
% Create a simple rectangular tabletop.
% Coordinates are relative to the Panda base frame.

% Table dimensions
table.xLimits = [-0.35 0.85];
table.yLimits = [-0.45 0.45];

table.topZ = 0.00;
table.thickness = 0.12;
table.bottomZ = table.topZ - table.thickness;

table.length = diff(table.xLimits);
table.width = diff(table.yLimits);

% Collision box
tableObject = collisionBox( ...
    table.length, ...
    table.width, ...
    table.thickness);

% Center the box under the Panda mounting base.
tableCenter = [ ...
    mean(table.xLimits), ...
    mean(table.yLimits), ...
    mean([table.bottomZ table.topZ])];

tableObject.Pose = trvec2tform(tableCenter);

tableCollision = {tableObject};

end


function ax = drawPandaScene(c,s,ax)
    if nargin < 3 || ~isgraphics(ax)
        fig = figure('Name','Panda circular path following');
        ax = axes('Parent',fig);
    else
        cla(ax);
    end
    hold(ax,'off');
    show(c.robot,[s.q.' c.fingers],'Parent',ax,'Frames','off');
    hold(ax,'on');
    
    % Draw the tabletop using the shared geometry definition.

    x = c.table.xLimits;
    y = c.table.yLimits;

    z = [c.table.bottomZ c.table.topZ];

    vertices = [ ...
        x(1) y(1) z(1);
        x(2) y(1) z(1);
        x(2) y(2) z(1);
        x(1) y(2) z(1);
        x(1) y(1) z(2);
        x(2) y(1) z(2);
        x(2) y(2) z(2);
        x(1) y(2) z(2)];

    faces = [ ...
        1 2 3 4;
        5 6 7 8;
        1 2 6 5;
        2 3 7 6;
        3 4 8 7;
        4 1 5 8];

    patch(ax, ...
        'Vertices',vertices, ...
        'Faces',faces, ...
        'FaceColor',[0.53 0.39 0.26], ...
        'EdgeColor','none');

    t = linspace(0,2*pi,181);
    plot3(ax,s.center(1)+s.radius*cos(t), ...
             s.center(2)+s.radius*sin(t), ...
             s.center(3)+zeros(size(t)),'b-','LineWidth',2);
    plot3(ax,s.p(1),s.p(2),s.p(3),'go','MarkerFaceColor','g');

    axis(ax,'equal');
    xlim(ax,[-0.4 0.9]); ylim(ax,[-0.5 0.5]); zlim(ax,[-0.15 1]);
    xlabel(ax,'X (m)'); ylabel(ax,'Y (m)'); zlabel(ax,'Z (m)');
    view(ax,135,24);
    grid(ax,'on');
end

function [obs,s] = pandaReset(c,stream)
    maxAttempts = 100;

    for attempt = 1:maxAttempts
        [obs,s] = sampleCandidate(c,stream);

        if referenceCompletesLap(c,s)
            return
        end
    end

    error('No start-circle pair passed validation in %d attempts.', ...
        maxAttempts)
end


function [passed,commands] = referenceCompletesLap(c,s)
    passed = false;
    commands = zeros(7,c.maxSteps);

    % Settings for the reference controller used during reset.
    phaseLead = 0.035;   % rad ahead of the current hand angle
    damping = 0.01;

    J = geometricJacobian(c.robot,[s.q.' c.fingers],c.eeName);
    Jv = J(4:6,1:7);

    for k = 1:c.maxSteps
        % Outside tolerance: approach the nearest point on the circle.
        % Inside tolerance: aim ahead in the required direction.
        targetPhase = s.phase;
        if s.tracking
            targetPhase = targetPhase + c.direction*phaseLead;
        end

        target = s.center + s.radius * ...
            [cos(targetPhase); sin(targetPhase); 0];

        % Convert hand displacement to seven joint increments.
        positionChange = target - s.p;
        dq = Jv.' * ((Jv*Jv.' + damping^2*eye(3)) \ positionChange);

        % Respect the same per-joint increment limit as the agent.
        dq = dq / max(1,max(abs(dq))/c.maxIncrement);

        if nargout > 1
            commands(:,k) = dq;
        end
        wasTracking = s.tracking;
        [~,~,done,s] = pandaStep(dq,s,c);

        % A rejected motion can return before sigmaMin is calculated.
        if done && s.reason ~= "success"
            return
        end

        % The reference must demonstrate one uninterrupted lap.
        if wasTracking && ~s.tracking
            return
        end

        if done
            passed = true;
            if nargout > 1
                commands = commands(:,1:k);
            end
            return
        end

        J = geometricJacobian(c.robot,[s.q.' c.fingers],c.eeName);
        Jv = J(4:6,1:7);
    end
end
